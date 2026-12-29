//! One synchronous MuJoCo run per worker thread. C ABI uses only by-value arrays.
//! A rejected command invalidates the run. Never reuse a previous output.
use std::cell::RefCell;
use weftlark::*;

const MS: u64 = 1_000_000;
const END: u32 = 1150;
// The model and the local C ABI fix the count, independently of protocol limits.
const N: usize = 22;
type Wave = Inline<N, N>;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Joints {
    q: [i32; N],
}
#[repr(C)]
#[derive(Default)]
pub struct Reply {
    seq: u32,
    command: Joints,
}
fn id(s: &str) -> Id {
    Id::new(s).unwrap()
}

#[derive(Default)]
struct Port {
    count: u32,
    next_ns: u64,
    stopped: bool,
}
impl Platform<Wave> for Port {
    fn try_write(&mut self, w: Write<Wave>) -> bool {
        if self.stopped || w.seq != self.count + 1 || w.starts_ns != self.next_ns {
            return false;
        }
        self.count += 1;
        self.next_ns += MS;
        true
    }
    fn barrier(&mut self, _: Key, now: u64, phase: Phase, _: Cause) {
        // A waiting lane cannot commit. The simulated actuator holds its last target.
        if phase == Phase::Waiting && now == self.next_ns {
            self.next_ns += 11 * MS;
        } else {
            self.stopped = true;
        }
    }
}

struct Spin(Skill, Values<N>);
impl LocalSkill<Wave> for Spin {
    fn identity(&self) -> Skill {
        self.0
    }
    fn decide(&mut self, f: Frame<'_, Wave>) -> Choice<Wave> {
        match f.observation {
            Some(o) if o.clear => Choice::Propose(Proposal {
                seq: f.last_seq + 1,
                sample: o.sample,
                expires_ns: f.now + 2 * MS,
                values: self.1,
            }),
            _ => Choice::None,
        }
    }
}

struct Run {
    lane: Resource<Port, (), Wave>,
    key: Key,
    skill: Skill,
    stamp: Stamp,
    count: u32,
    next: u32,
    review: Option<u32>,
}
impl Run {
    fn new(lo: Joints, hi: Joints, start: Joints, step: Joints, revision: u32) -> Check<Self> {
        let skill = Skill {
            name: id("spin"),
            revision: id(&format!("v1.{revision}")),
            mode: id("position"),
            criterion: id("thumb.1"),
        };
        let key = Key {
            resource: id("wave.right"),
            task: id("turn"),
            generation: 1,
        };
        let axes: [Axis; N] = std::array::from_fn(|i| Axis {
            name: id(&format!("wave.{i}")),
            unit: id("nrad"),
            min: lo.q[i],
            max: hi.q[i],
            max_step: step.q[i],
            initial: start.q[i],
        });
        let p = Profile::<Wave> {
            resource: key.resource,
            profile: id("wave.01.encoder.v2"),
            epoch: 1,
            clock: id("sim"),
            context: id("mujoco.3.10.0"),
            frame: id("fixed.wrist"),
            floor: 0,
            skill,
            tick_ns: MS,
            ttl_ns: 2 * MS,
            inputs: Axes::collect(axes.iter().map(|axis| Signal {
                name: axis.name,
                unit: axis.unit,
            }))?,
            axes: Axes::from_slice(&axes)?,
        };
        let mut r = Self {
            lane: Resource::bind(p, Port::default())?,
            key,
            skill,
            stamp: Stamp {
                clock: p.clock,
                context: p.context,
                ..Stamp::default()
            },
            count: 0,
            next: 0,
            review: None,
        };
        r.send(
            0,
            Event::Delegate(Grant {
                profile: p.profile,
                epoch: p.epoch,
                context: p.context,
                skill,
                goal: id("turn360.hold"),
                deadline_ns: (END as u64 + 2) * MS,
                lower: Values::from_slice(&lo.q)?,
                upper: Values::from_slice(&hi.q)?,
            }),
        )?;
        Ok(r)
    }
    fn send(&mut self, now: u64, event: Event<Wave>) -> Check<Option<Write<Wave>>> {
        self.lane.receive(now, event.role(), self.key, &event)
    }
    fn ask(&mut self, t: u32) -> Check<()> {
        // Only stationary target windows in the probe and coast may wait for a frame.
        if self.next != t
            || self.review.is_some()
            || !matches!(t, 90 | 180 | 220 | 280 | 310 | 330 | 350 | 360)
        {
            return Err(Error::SequenceOrder);
        }
        let now = t as u64 * MS;
        self.send(now, Event::Ack(self.count))?;
        self.send(
            now,
            Event::Ask(Ask {
                request: t,
                reason: id("contact.mismatch"),
                until_ns: now + 12 * MS,
            }),
        )?;
        self.review = Some(t);
        self.next = t + 11;
        Ok(())
    }
    fn advise(&mut self, t: u32, hint: &str) -> Check<()> {
        let request = self.review.ok_or(Error::WrongPhase)?;
        if t != request + 10 {
            return Err(Error::InvalidWindow);
        }
        self.send(
            t as u64 * MS,
            Event::Advise(Advice {
                request,
                context: self.stamp.context,
                goal: id("turn360.hold"),
                hint: id(hint),
            }),
        )?;
        Ok(())
    }
    fn advance(&mut self, t: u32, obs: Joints, target: Joints) -> Check<Reply> {
        if t != self.next || t >= END {
            return Err(Error::SequenceOrder);
        }
        let now = t as u64 * MS;
        // The next call acknowledges the preceding simulated actuator interval.
        if t > 0 && self.review.is_none() {
            self.send(now, Event::Ack(self.count))?;
        }
        self.send(
            now,
            Event::Observe(Observe {
                sample: t + 1,
                stamp: Stamp {
                    sampled_ns: now,
                    ..self.stamp
                },
                values: Values::from_slice(&obs.q)?,
                clear: true,
            }),
        )?;
        if let Some(request) = self.review {
            self.send(
                now,
                Event::Resume(Resume {
                    request,
                    sample: t + 1,
                }),
            )?;
            self.review = None;
        }
        self.lane.step(
            now,
            self.key,
            &mut Spin(self.skill, Values::from_slice(&target.q)?),
        )?;
        let w = self
            .send(now, Event::Commit(self.count + 1))?
            .ok_or(Error::NoDispatch)?;
        self.count = w.seq;
        self.next = t + 1;
        let mut command = Joints::default();
        command.q.copy_from_slice(w.values.as_slice());
        Ok(Reply {
            seq: w.seq,
            command,
        })
    }
    fn close(
        &mut self,
        target: Grade,
        constraints: Grade,
        history: Grade,
        exited: bool,
    ) -> Check<Outcome> {
        if self.next != END || self.review.is_some() {
            return Err(Error::NoDispatch);
        }
        let now = END as u64 * MS;
        self.send(now, Event::Ack(self.count))?;
        self.send(now, Event::Finish)?;
        self.send(
            now,
            Event::Effect(Effect {
                stamp: Stamp {
                    sampled_ns: now,
                    ..self.stamp
                },
                proof: 1,
                exited,
            }),
        )?;
        self.send(
            now,
            Event::Verify(Assessment {
                proof: 1,
                criterion: self.skill.criterion,
                goal: id("turn360.hold"),
                target,
                constraints,
                history,
            }),
        )?;
        self.send(now, Event::Exit(1))?;
        Ok(self.lane.status().outcome)
    }
}
thread_local! {static RUN:RefCell<Option<Run>>=const{RefCell::new(None)};}
#[no_mangle]
pub extern "C" fn begin(
    lo: Joints,
    hi: Joints,
    start: Joints,
    step: Joints,
    revision: u32,
) -> bool {
    RUN.with_borrow_mut(|slot| {
        if slot.is_some() {
            return false;
        }
        *slot = Run::new(lo, hi, start, step, revision).ok();
        slot.is_some()
    })
}
#[no_mangle]
pub extern "C" fn advance(t: u32, obs: Joints, target: Joints) -> Reply {
    RUN.with_borrow_mut(|slot| {
        if let Some(reply) = slot.as_mut().and_then(|r| r.advance(t, obs, target).ok()) {
            return reply;
        }
        *slot = None;
        Reply::default()
    })
}
#[no_mangle]
pub extern "C" fn ask_contact(t: u32) -> bool {
    RUN.with_borrow_mut(|s| s.as_mut().is_some_and(|r| r.ask(t).is_ok()))
}
#[no_mangle]
pub extern "C" fn advise_contact(t: u32, code: u32) -> bool {
    let hint = match code {
        0 => "hold.replan",
        1 => "launch.checked",
        2 => "catch.visual",
        3 => "catch.fallback",
        4 => "support.recheck",
        _ => return false,
    };
    RUN.with_borrow_mut(|s| s.as_mut().is_some_and(|r| r.advise(t, hint).is_ok()))
}
fn grade(x: i32) -> Grade {
    match x {
        0 => Grade::Fail,
        1 => Grade::Pass,
        _ => Grade::Unknown,
    }
}
#[no_mangle]
pub extern "C" fn finish(target: i32, constraints: i32, history: i32, exited: bool) -> i32 {
    RUN.with_borrow_mut(|slot| {
        match slot.take().and_then(|mut r| {
            r.close(grade(target), grade(constraints), grade(history), exited)
                .ok()
        }) {
            Some(Outcome::Success) => 1,
            Some(Outcome::Failure) => 0,
            Some(Outcome::Unknown) => -1,
            None => -2,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run() -> Run {
        Run::new(
            Joints::default(),
            Joints { q: [100; N] },
            Joints::default(),
            Joints { q: [10; N] },
            1,
        )
        .unwrap()
    }
    #[test]
    fn check_encoder_order_and_reject_bad_final_joint() {
        let mut r = run();
        let p = r.lane.profile();
        assert_eq!(p.inputs.len(), N);
        for (i, input) in p.inputs.as_slice().iter().enumerate() {
            assert_eq!(input.name, id(&format!("wave.{i}")));
            assert_eq!(input.unit, id("nrad"));
        }
        let mut target = Joints { q: [1; N] };
        target.q[N - 1] = 11;
        assert!(matches!(
            r.advance(0, Joints::default(), target),
            Err(Error::StepLimit)
        ));
        assert_eq!(r.count, 0);
        assert!(r.lane.pending().is_none());
    }
    #[test]
    fn contact_review_requires_advice_and_fresh_encoders() {
        let j = Joints::default();
        for valid in [false, true] {
            let mut r = run();
            for t in 0..90 {
                r.advance(t, j, j).unwrap();
            }
            assert!(r.ask(89).is_err());
            r.ask(90).unwrap();
            assert!(r.advance(91, j, j).is_err());
            assert!(r.advise(99, "hold.replan").is_err());
            if !valid {
                assert!(r.advance(101, j, j).is_err());
                continue;
            }
            r.advise(100, "hold.replan").unwrap();
            assert_eq!(r.advance(101, j, j).unwrap().seq, 91);
            for t in 102..END {
                r.advance(t, j, j).unwrap();
            }
            assert_eq!(
                r.close(Grade::Fail, Grade::Pass, Grade::Fail, true),
                Ok(Outcome::Failure)
            );
        }
    }
    #[test]
    fn reject() {
        let j = Joints::default();
        assert!(matches!(
            run().advance(0, j, Joints { q: [11; N] }),
            Err(Error::StepLimit)
        ));
        assert!(matches!(run().advance(1, j, j), Err(Error::SequenceOrder)));
        let mut r = run();
        r.send(0, Event::Veto(true)).unwrap();
        assert!(r.advance(0, j, j).is_err());
    }
    #[test]
    fn check_exit_and_evidence() {
        use Grade::*;
        for (h, e, expected) in [
            (Fail, true, Ok(Outcome::Failure)),
            (Unknown, true, Ok(Outcome::Unknown)),
            (Pass, false, Err(Error::NotExited)),
            (Pass, true, Ok(Outcome::Success)),
        ] {
            let mut r = run();
            for t in 0..END {
                r.advance(t, Joints::default(), Joints::default()).unwrap();
            }
            assert_eq!(r.close(Pass, Pass, h, e), expected);
        }
    }
}
