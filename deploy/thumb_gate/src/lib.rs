//! One synchronous MuJoCo run per worker thread. C ABI uses only by-value arrays.
//! A rejected command invalidates the run. Never reuse a previous output.
use std::cell::RefCell;
use weftlark::*;

const MS: u64 = 1_000_000;
const END: u32 = 1150;
// The model and the local C ABI fix the count, independently of protocol limits.
const N: usize = 22;
const LIMIT: u32 = 2000;
const CONTACT: usize = N + 3;
type Wave = Inline<N, CONTACT>;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Touch {
    mn: [i32; 3],
}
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
    release: bool,
    end: Option<u32>,
}
impl Run {
    fn new(lo: Joints, hi: Joints, start: Joints, step: Joints, revision: u32) -> Check<Self> {
        Self::configure(lo, hi, start, step, revision, false)
    }
    fn configure(
        lo: Joints,
        hi: Joints,
        start: Joints,
        step: Joints,
        revision: u32,
        release: bool,
    ) -> Check<Self> {
        let skill = Skill {
            name: id("spin"),
            revision: id(&format!("v{}.{revision}", if release { 2 } else { 1 })),
            mode: id("position"),
            criterion: id(if release {
                "thumb.release.1"
            } else {
                "thumb.1"
            }),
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
        let mut channels = [Signal::default(); CONTACT];
        for (a, s) in axes.iter().zip(&mut channels) {
            *s = Signal {
                name: a.name,
                unit: a.unit,
            };
        }
        for (s, n) in channels[N..].iter_mut().zip(["thumb", "index", "middle"]) {
            *s = Signal {
                name: id(n),
                unit: id("mN"),
            };
        }
        let p = Profile::<Wave> {
            resource: key.resource,
            profile: id(if release {
                "wave.01.release.v1"
            } else {
                "wave.01.encoder.v2"
            }),
            epoch: 1,
            clock: id("sim"),
            context: id("mujoco.3.10.0"),
            frame: id("fixed.wrist"),
            floor: 0,
            skill,
            tick_ns: MS,
            ttl_ns: 2 * MS,
            inputs: Axes::from_slice(&channels[..if release { CONTACT } else { N }])?,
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
            release,
            end: if release { None } else { Some(END) },
        };
        r.send(
            0,
            Event::Delegate(Grant {
                profile: p.profile,
                epoch: p.epoch,
                context: p.context,
                skill,
                goal: id("turn360.hold"),
                deadline_ns: (if release { LIMIT } else { END } as u64 + 2) * MS,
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
        if self.release
            || self.next != t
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
        self.tick(t, obs, None, target, false)
    }
    fn tick(
        &mut self,
        t: u32,
        obs: Joints,
        pads: Option<Touch>,
        target: Joints,
        launch: bool,
    ) -> Check<Reply> {
        if t != self.next || t >= self.end.unwrap_or(LIMIT) || self.release != pads.is_some() {
            return Err(Error::SequenceOrder);
        }
        if launch {
            if !self.release || self.end.is_some() || !(110..=LIMIT - 1040).contains(&t) {
                return Err(Error::InvalidWindow);
            }
            self.end = Some(t + 1040);
        }
        if self.end.is_none() && t >= LIMIT - 1040 {
            return Err(Error::InvalidWindow);
        }
        let mut signals = [0; CONTACT];
        signals[..N].copy_from_slice(&obs.q);
        if let Some(v) = pads {
            if v.mn.iter().any(|x| !(0..=20000).contains(x)) {
                return Err(Error::InvalidEvent);
            }
            signals[N..].copy_from_slice(&v.mn);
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
                values: Values::from_slice(&signals[..if self.release { CONTACT } else { N }])?,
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
        if Some(self.next) != self.end || self.review.is_some() {
            return Err(Error::NoDispatch);
        }
        let now = self.next as u64 * MS;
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
// New profile for bounded recovery. A control candidate may regrip before
// launch. It cannot move the original two-second deadline or launch twice.
#[no_mangle]
pub extern "C" fn begin_release(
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
        *slot = Run::configure(lo, hi, start, step, revision, true).ok();
        slot.is_some()
    })
}
#[no_mangle]
pub extern "C" fn release_tick(
    t: u32,
    obs: Joints,
    pads: Touch,
    target: Joints,
    launch: bool,
) -> Reply {
    RUN.with_borrow_mut(|slot| {
        if let Some(reply) = slot
            .as_mut()
            .and_then(|r| r.tick(t, obs, Some(pads), target, launch).ok())
        {
            return reply;
        }
        *slot = None;
        Reply::default()
    })
}
#[no_mangle]
pub extern "C" fn release_veto(t: u32) -> bool {
    RUN.with_borrow_mut(|slot| {
        if !slot.as_ref().is_some_and(|r| r.release && t == r.next) {
            return false;
        }
        // End only this simulation. Do not issue an exit proof or claim a safe posture.
        slot.take()
            .unwrap()
            .send(t as u64 * MS, Event::Veto(true))
            .is_ok()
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
    fn release_requires_contacts_and_one_launch() {
        let j = Joints::default();
        let p = Some(Touch::default());
        let mut r =
            Run::configure(j, Joints { q: [100; N] }, j, Joints { q: [10; N] }, 1, true).unwrap();
        assert_eq!(r.lane.profile().inputs.len(), CONTACT);
        assert!(r.advance(0, j, j).is_err());
        assert!(r.tick(0, j, p, j, true).is_err());
        assert!(r
            .tick(0, j, Some(Touch { mn: [0, -1, 1] }), j, false)
            .is_err());
        for t in 0..520 {
            r.tick(t, j, p, j, false).unwrap();
        }
        assert!(r
            .close(Grade::Pass, Grade::Pass, Grade::Pass, true)
            .is_err());
        r.tick(520, j, p, j, true).unwrap();
        assert!(r.tick(521, j, p, j, true).is_err());
        for t in 521..1560 {
            r.tick(t, j, p, j, false).unwrap();
        }
        assert!(r.tick(1560, j, p, j, false).is_err());
        assert_eq!(
            r.close(Grade::Pass, Grade::Pass, Grade::Fail, true),
            Ok(Outcome::Failure)
        );
        assert!(begin_release(
            j,
            Joints { q: [100; N] },
            j,
            Joints { q: [10; N] },
            2
        ));
        assert_eq!(release_tick(0, j, Touch::default(), j, false).seq, 1);
        assert!(!release_veto(2));
        assert!(release_veto(1));
        assert_eq!(release_tick(1, j, Touch::default(), j, false).seq, 0);
        assert_eq!(finish(1, 1, 1, true), -2);
    }
    #[test]
    fn revocation_clears_the_candidate_and_sample_but_not_the_skill() {
        // Protocol fixture only. No simulation is reset or resumed by this test.
        #[derive(Default)]
        struct Witness(Vec<Write<Wave>>);
        impl Platform<Wave> for Witness {
            fn try_write(&mut self, w: Write<Wave>) -> bool {
                self.0.push(w);
                true
            }
            fn barrier(&mut self, _: Key, _: u64, _: Phase, _: Cause) {}
        }
        let j = Joints::default();
        let r =
            Run::configure(j, Joints { q: [100; N] }, j, Joints { q: [10; N] }, 1, true).unwrap();
        let old = r.key;
        let new = Key {
            generation: 2,
            ..old
        };
        let p = r.lane.profile();
        let mut sink = Witness::default();
        let mut lane = Resource::bind(p.clone(), &mut sink).unwrap();
        let issue = Event::Delegate(Grant {
            profile: p.profile,
            epoch: p.epoch,
            context: p.context,
            skill: r.skill,
            goal: id("turn360.hold"),
            deadline_ns: 40 * MS,
            lower: Values::from_slice(&[0; N]).unwrap(),
            upper: Values::from_slice(&[100; N]).unwrap(),
        });
        let reading = |t, sample| {
            Event::Observe(Observe {
                sample,
                stamp: Stamp {
                    sampled_ns: t,
                    ..r.stamp
                },
                values: Values::from_slice(&[0; CONTACT]).unwrap(),
                clear: true,
            })
        };
        let mut skill = Spin(r.skill, Values::from_slice(&[1; N]).unwrap());
        lane.receive(0, Role::Issuer, old, &issue).unwrap();
        lane.receive(MS, Role::Observer, old, &reading(MS, 1))
            .unwrap();
        lane.step(MS, old, &mut skill).unwrap();
        assert!(lane.pending().is_some());
        lane.receive(MS, Role::Issuer, old, &Event::Revoke).unwrap();
        assert!(lane.pending().is_none());
        assert!(lane
            .receive(MS, Role::Writer, old, &Event::Commit(1))
            .is_err());
        assert_eq!(
            lane.receive(MS, Role::Issuer, new, &issue),
            Err(Error::Busy)
        );
        // Only the isolated witness supplies exit evidence. A veto in the
        // actual simulator still terminates the run without this evidence.
        let exit = Event::Effect(Effect {
            stamp: Stamp {
                sampled_ns: 2 * MS,
                ..r.stamp
            },
            proof: 1,
            exited: true,
        });
        lane.receive(2 * MS, Role::Observer, old, &exit).unwrap();
        lane.receive(2 * MS, Role::Platform, old, &Event::Exit(1))
            .unwrap();
        lane.receive(2 * MS, Role::Issuer, new, &issue).unwrap();
        assert_eq!(
            lane.step(2 * MS, old, &mut skill),
            Err(Error::WrongGeneration)
        );
        lane.step(2 * MS, new, &mut skill).unwrap();
        assert!(lane.pending().is_none());
        lane.receive(2 * MS, Role::Observer, new, &reading(2 * MS, 1))
            .unwrap();
        lane.step(2 * MS, new, &mut skill).unwrap();
        lane.receive(2 * MS, Role::Writer, new, &Event::Commit(1))
            .unwrap();
        assert_eq!(sink.0.len(), 1);
        assert_eq!(sink.0[0].key, new);
        assert_eq!(sink.0[0].values.as_slice(), &[1; N]);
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
