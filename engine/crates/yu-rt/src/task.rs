use std::collections::BTreeMap;

use yu_log::Boundary;

use crate::code;
use crate::diag;

pub type TaskId = String;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TaskView {
    pub id: TaskId,
    pub script_id: u32,
    pub pc: u32,

    pub enabled: bool,

    pub active: bool,
    pub priority: i64,
    pub finished: bool,
    pub main: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    Continue,

    Yield,

    TextYield,

    Finish,

    ExitProgram { restart: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramExit {
    pub restart: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    RequestExtraFrame,

    SpawnTask(TaskSeed),

    SetEnabled(TaskId, bool),

    SetActive(TaskId, bool),

    FinishTask(TaskId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskSeed {
    pub id: TaskId,

    pub script_id: u32,

    pub pc: u32,

    pub enabled: bool,

    pub active: bool,

    pub priority: i64,

    pub main: bool,
}

impl TaskSeed {
    pub fn main(script_id: u32, pc: u32) -> Self {
        Self {
            id: MAIN_TASK_ID.to_string(),
            script_id,
            pc,
            enabled: true,

            active: true,

            priority: 100,
            main: true,
        }
    }
}

pub const MAIN_TASK_ID: &str = "SYSTEM";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskNode {
    pub id: TaskId,
    pub main: bool,
    pub script_id: u32,
    pub pc: u32,

    pub wait_frames: u32,

    pub deadline_ms: Option<u32>,

    pub enabled: bool,

    pub active: bool,

    pub priority: i64,

    pub finished: bool,

    pub text_rest: bool,

    pub last_frame: u64,

    pub seq: u64,

    pub steps: u64,
}

impl TaskNode {
    fn from_seed(seed: TaskSeed, seq: u64) -> Self {
        Self {
            id: seed.id,
            main: seed.main,
            script_id: seed.script_id,
            pc: seed.pc,
            wait_frames: 0,
            deadline_ms: None,
            enabled: seed.enabled,
            active: seed.active,
            priority: seed.priority,
            finished: false,
            text_rest: false,
            last_frame: 0,
            seq,
            steps: 0,
        }
    }

    fn reconfigure(&mut self, seed: TaskSeed) {
        self.script_id = seed.script_id;
        self.pc = seed.pc;
        self.wait_frames = 0;
        self.deadline_ms = None;
        self.enabled = seed.enabled;
        self.active = seed.active;
        self.priority = seed.priority;
        self.finished = false;
        self.text_rest = false;
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChainReport {
    pub logical_frames: u32,
    pub tasks_stepped: u64,
    pub commands_pumped: u64,

    pub errors: Vec<String>,
    pub main_finished: bool,

    pub program_exit: Option<ProgramExit>,
}

pub trait TaskExecutor {
    fn begin_logical_frame(&mut self, _frame: u64) {}

    fn end_logical_frame(&mut self, _frame: u64) {}

    fn step_command(&mut self, task: &mut TaskNode) -> Result<StepOutcome, String>;

    fn step_burst(&mut self, task: &mut TaskNode, limit: usize) -> (usize, Result<StepOutcome, String>) {
        let _ = limit;
        (1, self.step_command(task))
    }

    fn sync_task_view(&mut self, _view: Vec<TaskView>) {}

    /// The VM can refresh its snapshot in place. Keep the owned view callback
    /// for executors that retain or inspect complete scheduler snapshots.
    fn sync_task_nodes(&mut self, nodes: &[TaskNode], pending: &[TaskNode]) {
        self.sync_task_view(view_of(nodes, pending));
    }

    fn drain_effects(&mut self) -> Vec<Effect> {
        Vec::new()
    }

    fn task_removed(&mut self, _id: &str) {}

    fn text_advance_requested(&self) -> bool {
        false
    }

    fn text_auto_mode(&self) -> bool {
        false
    }

    fn consume_text_clear_request(&mut self) {}

    fn text_reveal_complete(&self) -> bool {
        false
    }

    fn dialog_pending(&self, _task: &str) -> bool {
        false
    }
}

pub struct Scheduler {
    nodes: Vec<TaskNode>,
    frame: u64,
    next_seq: u64,
    order_dirty: bool,

    extra_frame: bool,

    pump_cap: Option<usize>,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Scheduler {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            frame: 0,
            next_seq: 0,
            order_dirty: false,
            extra_frame: false,
            pump_cap: None,
        }
    }

    #[must_use]
    pub fn live_tasks(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| !n.finished && n.active && n.enabled)
            .count()
    }

    pub fn with_pump_cap(mut self, cap: Option<usize>) -> Self {
        self.pump_cap = cap;
        self
    }

    pub fn set_pump_cap(&mut self, cap: Option<usize>) {
        self.pump_cap = cap;
    }

    pub fn spawn(&mut self, seed: TaskSeed) -> usize {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        insert_sorted(&mut self.nodes, TaskNode::from_seed(seed, seq))
    }

    pub fn upsert(&mut self, seed: TaskSeed) -> usize {
        if let Some(i) = self.nodes.iter().position(|n| n.id == seed.id) {
            let mut node = self.nodes.remove(i);
            node.reconfigure(seed);
            // Insertion orders ties by insertion time, the end-of-frame
            // order instead uses the original sequence of this task.
            self.order_dirty = true;
            insert_sorted(&mut self.nodes, node)
        } else {
            self.spawn(seed)
        }
    }

    pub fn finish_by_id(&mut self, id: &str) -> bool {
        match self.nodes.iter().position(|n| n.id == id) {
            Some(i) => {
                self.nodes.remove(i);
                true
            }
            None => false,
        }
    }

    pub fn set_enabled(&mut self, id: &str, enabled: bool) -> bool {
        match self.nodes.iter_mut().find(|n| n.id == id) {
            Some(n) => {
                n.enabled = enabled;
                true
            }
            None => false,
        }
    }

    pub fn nodes(&self) -> &[TaskNode] {
        &self.nodes
    }

    pub fn node(&self, i: usize) -> Option<&TaskNode> {
        self.nodes.get(i)
    }

    pub fn node_mut(&mut self, id: &str) -> Option<&mut TaskNode> {
        self.order_dirty = true;
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    pub fn find_by_id(&self, id: &str) -> Option<&TaskNode> {
        self.nodes.iter().find(|n| n.id == id && !n.finished)
    }

    pub fn main_node(&self) -> Option<&TaskNode> {
        self.nodes.iter().find(|n| n.main && !n.finished)
    }

    pub fn frame(&self) -> u64 {
        self.frame
    }

    pub fn text_waiting(&self) -> bool {
        self.nodes.iter().any(|n| n.text_rest)
    }

    pub fn tick_frame(&mut self, exec: &mut dyn TaskExecutor, now_ms: u32) -> ChainReport {
        let mut report = ChainReport::default();

        loop {
            self.extra_frame = false;
            self.frame = self.frame.wrapping_add(1);
            exec.begin_logical_frame(self.frame);
            self.step_frame(exec, now_ms, &mut report);
            exec.end_logical_frame(self.frame);
            report.logical_frames += 1;

            if report.program_exit.is_some() {
                break;
            }
            if !self.extra_frame {
                break;
            }
        }

        if let Some(m) = self.nodes.iter().find(|n| n.main) {
            report.main_finished |= m.finished;
        }
        if report.program_exit.is_some() {
            report.main_finished = true;
            for n in &mut self.nodes {
                n.finished = true;
            }
        }
        self.nodes.retain(|n| !n.finished);
        report
    }

    fn step_frame(&mut self, exec: &mut dyn TaskExecutor, now_ms: u32, report: &mut ChainReport) {
        let stamp = self.frame;
        let mut nodes = std::mem::take(&mut self.nodes);

        let mut ctx = PumpCtx {
            cap: self.pump_cap,
            extra: false,
            pending: Vec::new(),
            next_seq: self.next_seq,
            program_exit: None,
            view_dirty: true,
            order_dirty: std::mem::take(&mut self.order_dirty),
            next_index: 0,
        };
        // New tasks stay in pending until the next logical frame. Removal
        // adjusts next_index; reconfiguring an existing task keeps its slot.
        while ctx.next_index < nodes.len() {
            let i = ctx.next_index;
            ctx.next_index += 1;
            if nodes[i].last_frame == stamp {
                continue;
            }
            nodes[i].last_frame = stamp;
            if !nodes[i].enabled || !nodes[i].active || nodes[i].finished {
                continue;
            }

            if nodes[i].text_rest {
                if exec.text_auto_mode() && !exec.text_reveal_complete() {
                    continue;
                }
                nodes[i].text_rest = false;

                exec.consume_text_clear_request();
            }

            if exec.dialog_pending(&nodes[i].id) {
                continue;
            }

            if nodes[i].wait_frames > 0 {
                nodes[i].wait_frames -= 1;
            }
            let time_resting = match nodes[i].deadline_ms {
                Some(d) if now_ms < d => true,
                Some(_) => {
                    nodes[i].deadline_ms = None;
                    false
                }
                None => false,
            };
            if nodes[i].wait_frames > 0 || time_resting {
                continue;
            }
            pump_node(exec, &mut nodes, i, &mut ctx, report);
            report.tasks_stepped += 1;
            if ctx.program_exit.is_some() {
                break;
            }
        }
        self.next_seq = ctx.next_seq;
        let extra = ctx.extra;
        let mut pending = std::mem::take(&mut ctx.pending);
        if ctx.program_exit.is_some() {
            for n in pending.iter_mut() {
                n.finished = true;
            }
            pending.clear();
        }
        if ctx.order_dirty || !pending.is_empty() {
            nodes.append(&mut pending);
            sort_nodes(&mut nodes);
        }
        self.nodes = nodes;
        self.extra_frame |= extra;
        report.program_exit = ctx.program_exit;
    }
}

fn insert_sorted(nodes: &mut Vec<TaskNode>, node: TaskNode) -> usize {
    let pos = nodes
        .iter()
        .position(|n| n.priority < node.priority)
        .unwrap_or(nodes.len());
    nodes.insert(pos, node);
    pos
}

fn sort_nodes(nodes: &mut [TaskNode]) {
    nodes.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.seq.cmp(&b.seq)));
}

fn view_of(nodes: &[TaskNode], pending: &[TaskNode]) -> Vec<TaskView> {
    nodes
        .iter()
        .chain(pending.iter())
        .map(|n| TaskView {
            id: n.id.clone(),
            script_id: n.script_id,
            pc: n.pc,
            enabled: n.enabled,
            active: n.active,
            priority: n.priority,
            finished: n.finished,
            main: n.main,
        })
        .collect()
}

struct PumpCtx {
    cap: Option<usize>,
    extra: bool,
    pending: Vec<TaskNode>,
    next_seq: u64,

    program_exit: Option<ProgramExit>,

    view_dirty: bool,
    order_dirty: bool,
    next_index: usize,
}

fn pump_node(
    exec: &mut dyn TaskExecutor,
    nodes: &mut Vec<TaskNode>,
    mut cur: usize,
    ctx: &mut PumpCtx,
    report: &mut ChainReport,
) {
    let cap = ctx.cap;
    let mut pumped = 0usize;
    let mut finished = false;

    let seq = nodes[cur].seq;

    if ctx.view_dirty {
        exec.sync_task_nodes(nodes, &ctx.pending);
        ctx.view_dirty = false;
    }
    loop {
        if let Some(cap) = cap {
            if pumped >= cap {
                break;
            }
        }

        let budget = cap.map_or(usize::MAX, |c| c.saturating_sub(pumped));
        let priority = nodes[cur].priority;
        let (ran, out) = exec.step_burst(&mut nodes[cur], budget);
        ctx.order_dirty |= priority != nodes[cur].priority || seq != nodes[cur].seq;
        let mut chain_changed = false;
        for effect in exec.drain_effects() {
            match effect {
                Effect::RequestExtraFrame => ctx.extra = true,
                Effect::SpawnTask(seed) => {
                    if let Some(n) = nodes.iter_mut().find(|n| n.id == seed.id) {
                        ctx.order_dirty |= n.priority != seed.priority;
                        n.reconfigure(seed);
                    } else if let Some(n) = ctx.pending.iter_mut().find(|n| n.id == seed.id) {
                        n.reconfigure(seed);
                    } else {
                        let s = ctx.next_seq;
                        ctx.next_seq = ctx.next_seq.wrapping_add(1);
                        ctx.pending.push(TaskNode::from_seed(seed, s));
                    }
                    chain_changed = true;
                }
                Effect::SetEnabled(id, on) => {
                    if let Some(n) = nodes.iter_mut().find(|n| n.id == id) {
                        n.enabled = on;
                    } else if let Some(n) = ctx.pending.iter_mut().find(|n| n.id == id) {
                        n.enabled = on;
                    }

                    chain_changed = true;
                }
                Effect::SetActive(id, on) => {
                    if let Some(n) = nodes.iter_mut().find(|n| n.id == id) {
                        n.active = on;
                    } else if let Some(n) = ctx.pending.iter_mut().find(|n| n.id == id) {
                        n.active = on;
                    }
                    chain_changed = true;
                }
                Effect::FinishTask(id) => {
                    if let Some(pos) = nodes.iter().position(|n| n.id == id && !n.finished) {
                        nodes.remove(pos);
                        if pos < ctx.next_index {
                            ctx.next_index -= 1;
                        }
                        if pos < cur {
                            cur -= 1;
                        } else if pos == cur {
                            finished = true;
                        }
                        exec.task_removed(&id);
                    } else if let Some(pos) = ctx.pending.iter().position(|n| n.id == id) {
                        ctx.pending.remove(pos);
                        exec.task_removed(&id);
                    }
                    chain_changed = true;
                }
            }
        }
        if chain_changed {
            exec.sync_task_nodes(nodes, &ctx.pending);
            ctx.view_dirty = false;
        }
        if finished {
            pumped += ran.saturating_sub(1);
            break;
        }

        match out {
            Ok(StepOutcome::Continue) => {
                pumped += ran;
                if nodes[cur].seq != seq {
                    break;
                }
            }
            Ok(StepOutcome::Yield | StepOutcome::TextYield) => {
                pumped += ran;
                nodes[cur].steps += 1;
                if matches!(out, Ok(StepOutcome::TextYield)) {
                    nodes[cur].text_rest = true;
                }
                break;
            }
            Ok(StepOutcome::Finish) => {
                pumped += ran;
                nodes[cur].finished = true;
                nodes[cur].steps += 1;

                ctx.view_dirty = true;
                break;
            }
            Ok(StepOutcome::ExitProgram { restart }) => {
                pumped += ran;
                nodes[cur].finished = true;
                nodes[cur].steps += 1;
                ctx.program_exit = Some(ProgramExit { restart });
                ctx.view_dirty = true;
                break;
            }
            Err(e) => {
                pumped += ran.saturating_sub(1);

                let (id, script_id, pc, main) = (
                    nodes[cur].id.clone(),
                    nodes[cur].script_id,
                    nodes[cur].pc,
                    nodes[cur].main,
                );
                report.errors.push(format!("task {id} s{script_id} pc{pc}: {e}"));
                if main {
                    report.main_finished = true;
                }
                nodes[cur].finished = true;
                nodes[cur].steps += 1;
                ctx.view_dirty = true;
                break;
            }
        }
    }
    report.commands_pumped += pumped as u64;
}

pub fn task_ids(nodes: &[TaskNode]) -> BTreeMap<&str, (u32, u32)> {
    nodes.iter().map(|n| (n.id.as_str(), (n.script_id, n.pc))).collect()
}

pub fn nesting_error(what: &str, depth: usize, limit: usize) -> yu_log::Diag {
    diag::fatal(
        code::rt::NESTING,
        Boundary::Script,
        format!("{what} nesting over the cap: now {depth}, engine cap {limit}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};

    struct MockExec {
        scripts: HashMap<String, VecDeque<StepOutcome>>,
        effects_on_first: HashMap<String, Vec<Effect>>,
        first_seen: HashMap<String, usize>,
        calls: Vec<String>,

        view: Vec<TaskView>,

        unfinished_at_call: Vec<(String, Vec<String>)>,

        fail_once: HashMap<String, String>,
    }

    impl MockExec {
        fn new() -> Self {
            Self {
                scripts: HashMap::new(),
                effects_on_first: HashMap::new(),
                first_seen: HashMap::new(),
                calls: Vec::new(),
                view: Vec::new(),
                unfinished_at_call: Vec::new(),
                fail_once: HashMap::new(),
            }
        }
        fn script(mut self, id: &str, outs: Vec<StepOutcome>) -> Self {
            self.scripts.insert(id.to_string(), outs.into());
            self
        }
        fn effects(mut self, id: &str, e: Vec<Effect>) -> Self {
            self.effects_on_first.insert(id.to_string(), e);
            self
        }
        fn fail_once(mut self, id: &str, msg: &str) -> Self {
            self.fail_once.insert(id.to_string(), msg.to_string());
            self
        }
        fn count(&self, id: &str) -> usize {
            self.calls.iter().filter(|c| c.as_str() == id).count()
        }
    }

    impl TaskExecutor for MockExec {
        fn step_command(&mut self, task: &mut TaskNode) -> Result<StepOutcome, String> {
            self.calls.push(task.id.clone());
            let unfinished = self.view.iter().filter(|v| !v.finished).map(|v| v.id.clone()).collect();
            self.unfinished_at_call.push((task.id.clone(), unfinished));
            task.pc += 1;
            if let Some(msg) = self.fail_once.remove(&task.id) {
                return Err(msg);
            }
            Ok(self
                .scripts
                .get_mut(&task.id)
                .and_then(|q| q.pop_front())
                .unwrap_or(StepOutcome::Yield))
        }
        fn sync_task_view(&mut self, view: Vec<TaskView>) {
            self.view = view;
        }
        fn drain_effects(&mut self) -> Vec<Effect> {
            let Some(id) = self.calls.last().cloned() else {
                return Vec::new();
            };
            let n = self.first_seen.entry(id.clone()).or_insert(0);
            *n += 1;
            if *n == 1 {
                self.effects_on_first.remove(&id).unwrap_or_default()
            } else {
                Vec::new()
            }
        }
        fn task_removed(&mut self, _id: &str) {}
    }

    fn seed(id: &str) -> TaskSeed {
        TaskSeed {
            id: id.to_string(),
            script_id: 0,
            pc: 0,
            enabled: true,
            active: true,
            priority: 1,
            main: false,
        }
    }

    fn seed_z(id: &str, priority: i64) -> TaskSeed {
        TaskSeed { priority, ..seed(id) }
    }

    #[test]
    fn frame_wait_decrements_then_wakes() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        s.node_mut("a").unwrap().wait_frames = 2;
        let mut exec = MockExec::new().script("a", vec![StepOutcome::Yield]);
        s.tick_frame(&mut exec, 0);
        assert_eq!(exec.count("a"), 0, "FRAME=2 sleeps the first frame");
        s.tick_frame(&mut exec, 0);
        assert_eq!(exec.count("a"), 1, "wakes on the second frame");
    }

    #[test]
    fn time_deadline_gates_until_due() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        s.node_mut("a").unwrap().deadline_ms = Some(100);
        let mut exec = MockExec::new().script("a", vec![StepOutcome::Yield]);
        s.tick_frame(&mut exec, 99);
        assert_eq!(exec.count("a"), 0);
        s.tick_frame(&mut exec, 100);
        assert_eq!(exec.count("a"), 1);
    }

    #[test]
    fn task_extends_chain_and_new_task_runs_next_logical_frame() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        let mut exec = MockExec::new()
            .script("a", vec![StepOutcome::Yield])
            .effects("a", vec![Effect::RequestExtraFrame, Effect::SpawnTask(seed("b"))]);
        let r = s.tick_frame(&mut exec, 0);
        assert_eq!(r.logical_frames, 2);
        assert_eq!(exec.count("b"), 1);
    }

    #[test]
    fn one_step_per_logical_frame() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        let mut exec = MockExec::new().script("a", vec![StepOutcome::Yield]);
        s.tick_frame(&mut exec, 0);
        s.tick_frame(&mut exec, 0);
        assert_eq!(exec.count("a"), 2);
    }

    #[test]
    fn finished_and_disabled_are_skipped() {
        let mut s = Scheduler::new();
        s.spawn(seed("fin"));
        s.node_mut("fin").unwrap().finished = true;
        s.spawn(seed("dis"));
        s.node_mut("dis").unwrap().enabled = false;
        let mut exec = MockExec::new();
        s.tick_frame(&mut exec, 0);
        assert_eq!(exec.count("fin"), 0);
        assert_eq!(exec.count("dis"), 0);
    }

    #[test]
    fn taskend_effect_unlinks_by_id_immediately() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        s.spawn(seed("b"));
        let mut exec = MockExec::new()
            .script("a", vec![StepOutcome::Yield])
            .effects("a", vec![Effect::FinishTask("b".to_string())]);
        s.tick_frame(&mut exec, 0);
        assert!(
            s.find_by_id("b").is_none(),
            "after TASKEND the task is removed from the chain (EXIST is immediately 0)"
        );
        assert_eq!(exec.count("b"), 0);
    }

    #[test]
    fn taskend_of_self_stops_the_current_pump() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        let mut exec = MockExec::new()
            .script("a", vec![StepOutcome::Continue, StepOutcome::Continue])
            .effects("a", vec![Effect::FinishTask("a".to_string())]);
        s.tick_frame(&mut exec, 0);
        assert_eq!(
            exec.count("a"),
            1,
            "after TASKEND pumping stops immediately; the next command does not run"
        );
    }

    #[test]
    fn removing_previous_current_and_future_tasks_keeps_the_next_cursor() {
        let mut s = Scheduler::new();
        for id in ["a", "b", "c", "d", "e", "f"] {
            s.spawn(seed(id));
        }
        let mut exec = MockExec::new()
            .script("b", vec![StepOutcome::Continue, StepOutcome::TextYield])
            .effects(
                "b",
                vec![Effect::FinishTask("a".into()), Effect::FinishTask("d".into())],
            )
            .effects(
                "c",
                vec![
                    Effect::FinishTask("c".into()),
                    Effect::SpawnTask(seed_z("c", 5)),
                    Effect::FinishTask("e".into()),
                ],
            );
        let r = s.tick_frame(&mut exec, 0);
        assert_eq!(exec.calls, ["a", "b", "b", "c", "f"]);
        assert_eq!((r.tasks_stepped, r.commands_pumped), (4, 4));
        assert!(s.find_by_id("b").unwrap().text_rest);
        assert_eq!(s.find_by_id("c").unwrap().steps, 0);
        exec.calls.clear();
        s.tick_frame(&mut exec, 0);
        assert_eq!(exec.calls, ["c", "b", "f"]);
    }

    #[test]
    fn reconfigure_reorders_only_after_current_frame_and_never_runs_twice() {
        let mut s = Scheduler::new();
        for id in ["a", "b", "c", "d"] {
            s.spawn(seed(id));
        }
        let mut exec = MockExec::new().effects(
            "b",
            vec![
                Effect::SpawnTask(seed_z("a", 2)),
                Effect::SpawnTask(seed_z("d", 3)),
                Effect::SetEnabled("c".into(), false),
            ],
        );
        s.tick_frame(&mut exec, 0);
        assert_eq!(exec.calls, ["a", "b", "d"]);
        exec.calls.clear();
        s.tick_frame(&mut exec, 0);
        assert_eq!(exec.calls, ["d", "a", "b"]);
        exec.calls.clear();
        s.node_mut("b").unwrap().priority = 4;
        s.tick_frame(&mut exec, 0);
        assert_eq!(exec.calls, ["d", "a", "b"]);
        assert_eq!(s.nodes()[0].id, "b");
    }

    #[test]
    fn same_id_rebuild_starts_at_new_entry_after_taskend() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        s.node_mut("a").unwrap().pc = 99;
        let mut exec = MockExec::new()
            .script("a", vec![StepOutcome::Yield])
            .effects("a", vec![Effect::FinishTask("a".to_string())]);
        s.tick_frame(&mut exec, 0);
        assert!(s.find_by_id("a").is_none());
        let mut again = seed("a");
        again.pc = 7;
        s.spawn(again);
        assert_eq!(s.find_by_id("a").unwrap().pc, 7, "a rebuild does not reuse the old pc");
    }

    #[test]
    fn upsert_reconfigures_in_place() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        {
            let n = s.node_mut("a").unwrap();
            n.wait_frames = 5;
            n.finished = true;
        }
        let mut again = seed("a");
        again.pc = 42;
        s.upsert(again);
        let n = s.find_by_id("a").unwrap();
        assert_eq!(n.pc, 42);
        assert_eq!(n.wait_frames, 0);
        assert!(!n.finished);
    }

    #[test]
    fn higher_priority_runs_first_and_equal_priority_keeps_creation_order() {
        let mut s = Scheduler::new();
        s.spawn(seed_z("low", 1));
        s.spawn(seed_z("high", 300));
        s.spawn(seed_z("mid_a", 100));
        s.spawn(seed_z("mid_b", 100));
        let order: Vec<&str> = s.nodes().iter().map(|n| n.id.as_str()).collect();
        assert_eq!(order, vec!["high", "mid_a", "mid_b", "low"]);
        let mut exec = MockExec::new();
        s.tick_frame(&mut exec, 0);
        assert_eq!(
            exec.calls,
            vec!["high", "mid_a", "mid_b", "low"],
            "pump order = descending priority"
        );
    }

    #[test]
    fn main_task_defaults_to_priority_100_and_id_system() {
        let seed = TaskSeed::main(0, 0);
        assert_eq!(seed.id, "SYSTEM");
        assert_eq!(seed.priority, 100);
    }

    #[test]
    fn pump_without_budget() {
        let mut s = Scheduler::new();
        s.spawn(seed("a"));
        let mut v = vec![StepOutcome::Continue; 5000];
        v.push(StepOutcome::Yield);
        let mut exec = MockExec::new().script("a", v);
        let r = s.tick_frame(&mut exec, 0);
        assert_eq!(r.commands_pumped, 5001);
    }

    #[test]
    fn natural_finish_is_visible_to_next_task_in_same_frame() {
        let mut s = Scheduler::new();
        s.spawn(seed_z("a", 2));
        s.spawn(seed_z("b", 1));
        let mut exec = MockExec::new()
            .script("a", vec![StepOutcome::Finish])
            .script("b", vec![StepOutcome::Yield]);
        s.tick_frame(&mut exec, 0);
        let (_, b_view) = exec
            .unfinished_at_call
            .iter()
            .find(|(id, _)| id == "b")
            .expect("b must be pumped in the same logical frame");
        assert!(
            !b_view.iter().any(|id| id == "a"),
            "after A returns naturally, B in the same frame must see A ended (TASKINFO EXIST=0); actual view {b_view:?}"
        );
    }

    #[test]
    fn error_finish_is_visible_to_next_task_in_same_frame() {
        let mut s = Scheduler::new();
        s.spawn(seed_z("a", 2));
        s.spawn(seed_z("b", 1));
        let mut exec = MockExec::new()
            .fail_once("a", "boom")
            .script("b", vec![StepOutcome::Yield]);
        let r = s.tick_frame(&mut exec, 0);
        assert_eq!(r.errors.len(), 1, "errors must be recorded");
        let (_, b_view) = exec
            .unfinished_at_call
            .iter()
            .find(|(id, _)| id == "b")
            .expect("b must be pumped in the same logical frame");
        assert!(
            !b_view.iter().any(|id| id == "a"),
            "after A ends with an error, B in the same frame must see A ended; actual view {b_view:?}"
        );
    }
}
