use std::fmt;
use std::sync::Arc;

use crate::value::{ElemType, Value, VarRef};
use yu_log::Diag;

#[derive(Clone, Debug, PartialEq)]
pub enum VmEvent {
    FrameStart {
        frame: u64,
    },

    FrameEnd {
        frame: u64,
    },

    Command {
        frame: u64,
        script: u32,
        pc: u32,

        name: String,

        args: Vec<ArgValue>,
    },

    Jump {
        frame: u64,
        script: u32,
        pc: u32,
        to_pc: u32,
        to_script: u32,
        kind: JumpKind,
    },

    TaskSpawn {
        frame: u64,
        id: String,
        script: u32,
        pc: u32,
        enabled: bool,

        main: bool,
    },

    TaskFinish {
        frame: u64,
        id: String,
    },

    Wait {
        frame: u64,
        task: String,
        frames: Option<u32>,
        time_ms: Option<u32>,
    },

    Text {
        frame: u64,

        id: Vec<u8>,

        bytes: Vec<u8>,
    },

    ReturnCode {
        frame: u64,
        line: u32,
    },

    Fps {
        frame: u64,
        fps: u32,
        skip: bool,
    },

    SystemCall {
        frame: u64,
        name: String,
        args: Vec<ArgValue>,
    },

    DomainCall {
        frame: u64,
        domain: Domain,
        name: String,
        args: Vec<ArgValue>,
        script: Option<u32>,
        pc: Option<u32>,
    },

    End {
        frame: u64,
        restart: bool,
    },

    Diag {
        frame: u64,
        code: String,
        detail: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArgValue {
    pub slot: u8,
    pub value: Value,
    pub reference: Option<VarRef>,

    pub offset: bool,
}

impl ArgValue {
    pub fn new(slot: u8, value: Value) -> Self {
        Self {
            slot,
            value,
            reference: None,
            offset: false,
        }
    }

    pub fn with_ref(slot: u8, value: Value, var: VarRef) -> Self {
        Self {
            slot,
            value,
            reference: Some(var),
            offset: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DomainArg<'a> {
    pub name: std::borrow::Cow<'a, str>,

    pub slot: u8,

    pub value: &'a Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpKind {
    Go,
    Gosub,
    Return,
    IfFalse,
    Else,
    LoopBack,
    LoopBreak,
    LoopContinue,
    IfBreak,
    IfContinue,
    TaskStart,
}

impl JumpKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            JumpKind::Go => "go",
            JumpKind::Gosub => "gosub",
            JumpKind::Return => "return",
            JumpKind::IfFalse => "if_false",
            JumpKind::Else => "else",
            JumpKind::LoopBack => "loop_back",
            JumpKind::LoopBreak => "loop_break",
            JumpKind::LoopContinue => "loop_continue",
            JumpKind::IfBreak => "if_break",
            JumpKind::IfContinue => "if_continue",
            JumpKind::TaskStart => "task_start",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    Graphics,
    Sound,
    Input,
    File,
    Save,
    Menu,
    Window,
    Movie,
    Flash,
    Emote,
    System,
    Other,
}

impl Domain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Domain::Graphics => "graphics",
            Domain::Sound => "sound",
            Domain::Input => "input",
            Domain::File => "file",
            Domain::Save => "save",
            Domain::Menu => "menu",
            Domain::Window => "window",
            Domain::Movie => "movie",
            Domain::Flash => "flash",
            Domain::Emote => "emote",
            Domain::System => "system",
            Domain::Other => "other",
        }
    }
}

impl VmEvent {
    pub fn domain_args<'a>(&'a self, yscm: &'a crate::tables::YscmTable) -> Option<Vec<DomainArg<'a>>> {
        let VmEvent::DomainCall { name, args, .. } = self else {
            return None;
        };
        let opcode = yscm.index_of(name);
        Some(
            args.iter()
                .map(|a| {
                    let pname = opcode
                        .and_then(|i| yscm.param(i as u8, a.slot))
                        .map(|p| std::borrow::Cow::Borrowed(p.name.as_str()))
                        .unwrap_or_else(|| std::borrow::Cow::Owned(format!("@{}", a.slot)));
                    DomainArg {
                        name: pname,
                        slot: a.slot,
                        value: &a.value,
                    }
                })
                .collect(),
        )
    }

    pub fn sub(&self) -> &'static str {
        match self {
            VmEvent::FrameStart { .. } | VmEvent::FrameEnd { .. } => "frame",
            VmEvent::Command { .. } | VmEvent::Jump { .. } => "vm",
            VmEvent::TaskSpawn { .. } | VmEvent::TaskFinish { .. } | VmEvent::Wait { .. } => "task",
            VmEvent::Text { .. } | VmEvent::ReturnCode { .. } => "text",
            VmEvent::Fps { .. } => "system",
            VmEvent::SystemCall { .. } => "system",
            VmEvent::DomainCall { domain, .. } => domain.as_str(),
            VmEvent::End { .. } => "system",
            VmEvent::Diag { .. } => "diag",
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            VmEvent::FrameStart { .. } => "frame_start",
            VmEvent::FrameEnd { .. } => "frame_end",
            VmEvent::Command { .. } => "command",
            VmEvent::Jump { .. } => "jump",
            VmEvent::TaskSpawn { .. } => "task_spawn",
            VmEvent::TaskFinish { .. } => "task_finish",
            VmEvent::Wait { .. } => "wait",
            VmEvent::Text { .. } => "text",
            VmEvent::ReturnCode { .. } => "return_code",
            VmEvent::Fps { .. } => "fps",
            VmEvent::SystemCall { .. } => "system_call",
            VmEvent::DomainCall { .. } => "domain_call",
            VmEvent::End { .. } => "end",
            VmEvent::Diag { .. } => "diag",
        }
    }

    pub fn frame(&self) -> u64 {
        match self {
            VmEvent::FrameStart { frame }
            | VmEvent::FrameEnd { frame }
            | VmEvent::Command { frame, .. }
            | VmEvent::Jump { frame, .. }
            | VmEvent::TaskSpawn { frame, .. }
            | VmEvent::TaskFinish { frame, .. }
            | VmEvent::Wait { frame, .. }
            | VmEvent::Text { frame, .. }
            | VmEvent::ReturnCode { frame, .. }
            | VmEvent::Fps { frame, .. }
            | VmEvent::SystemCall { frame, .. }
            | VmEvent::DomainCall { frame, .. }
            | VmEvent::End { frame, .. }
            | VmEvent::Diag { frame, .. } => *frame,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MovieInfo {
    pub frames: u32,

    pub width: u32,

    pub height: u32,

    pub fps: u32,

    pub has_alpha: bool,
}

pub trait GraphicsHost {
    fn apply_event(&mut self, ev: &VmEvent);

    fn apply_cg(
        &mut self,
        id: &[u8],
        idno: Option<i64>,
        args: &[ArgValue],
        frame: u64,
        script: Option<u32>,
        pc: Option<u32>,
    ) {
        let mut all = Vec::with_capacity(args.len() + 2);
        all.push(ArgValue::new(0, Value::Str(id.to_vec())));
        if let Some(n) = idno {
            all.push(ArgValue::new(1, Value::Int(n)));
        }
        all.extend_from_slice(args);
        self.apply_domain(Domain::Graphics, "CG", &all, frame, script, pc);
    }

    fn apply_domain(
        &mut self,
        domain: Domain,
        name: &str,
        args: &[ArgValue],
        frame: u64,
        script: Option<u32>,
        pc: Option<u32>,
    ) {
        self.apply_event(&VmEvent::DomainCall {
            frame,
            domain,
            name: name.to_string(),
            args: args.to_vec(),
            script,
            pc,
        });
    }

    fn query(&mut self, command: &str, args: &[ArgValue]) -> Result<Value, Diag>;

    fn note_asset_size(&mut self, _key: &[u8], _width: u32, _height: u32) {}

    fn note_movie(&mut self, _key: &[u8], _info: MovieInfo) {}

    fn set_pointer(&mut self, _x: i64, _y: i64) {}

    fn capture_layer(&mut self, _id: &[u8]) -> Result<Option<CapturedImage>, Diag> {
        Ok(None)
    }

    fn restore_layer(&mut self, _id: &[u8], _image: &CapturedImage) -> Result<bool, Diag> {
        Ok(false)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MovieGeometry {
    pub x: f64,

    pub y: f64,

    pub sx: f64,

    pub sy: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MovieFrame<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MovieAudioInfo {
    pub sample_rate: u32,

    pub channels: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MovieBackend {
    #[default]
    Auto,
    Builtin,
    External,
}

impl MovieBackend {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "builtin" => Ok(Self::Builtin),
            "external" => Ok(Self::External),
            other => Err(format!(
                "movie_backend accepts only auto|builtin|external, got `{other}`"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Builtin => "builtin",
            Self::External => "external",
        }
    }
}

#[derive(Clone)]
pub struct MovieHostFactory(Arc<dyn Fn() -> Box<dyn MovieHost>>);

impl MovieHostFactory {
    #[must_use]
    pub fn new(create: impl Fn() -> Box<dyn MovieHost> + 'static) -> Self {
        Self(Arc::new(create))
    }

    #[must_use]
    pub fn create(&self) -> Box<dyn MovieHost> {
        (self.0)()
    }
}

impl fmt::Debug for MovieHostFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MovieHostFactory")
    }
}

pub trait MovieHost {
    fn open(&mut self, file: &[u8], bytes: &[u8]) -> Result<(), Diag>;

    /// Pass ownership to decoders which need the stream for the lifetime of playback.
    fn open_owned(&mut self, file: &[u8], bytes: Vec<u8>) -> Result<(), Diag> {
        self.open(file, &bytes)
    }

    fn set_playing(&mut self, playing: bool) -> Result<(), Diag>;

    fn set_volume(&mut self, volume: i64);

    fn set_geometry(&mut self, geometry: MovieGeometry);

    fn is_playing(&mut self) -> bool {
        true
    }

    fn media_size(&mut self) -> Option<(u32, u32)> {
        None
    }

    fn frame(&mut self, _now_ms: u64) -> Option<MovieFrame<'_>> {
        None
    }

    fn take_frame(&mut self, now_ms: u64) -> Option<(u32, u32, Vec<u8>)> {
        let frame = self.frame(now_ms)?;
        Some((frame.width, frame.height, frame.rgba.to_vec()))
    }

    fn recycle_frame_buffer(&mut self, _rgba: Vec<u8>) {}

    fn audio_written_pts(&self) -> Option<f64> {
        None
    }

    fn set_av_clock(&mut self, _clock_ms: Option<u64>) {}

    fn take_audio(&mut self, _out: &mut Vec<i16>) -> Option<MovieAudioInfo> {
        None
    }

    fn take_audio_limited(&mut self, out: &mut Vec<i16>, _max_frames: usize) -> Option<MovieAudioInfo> {
        self.take_audio(out)
    }

    fn backend_label(&self) -> &'static str {
        "custom"
    }

    fn close(&mut self);
}

pub trait SoundHost {
    fn apply_event(&mut self, ev: &VmEvent);

    fn advance(&mut self, _now_ms: u32) {}

    fn query(&mut self, command: &str, args: &[ArgValue]) -> Result<Value, Diag>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct VarSnapshot {
    pub ty: ElemType,

    pub dims: Vec<u32>,

    pub data: Vec<Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoadedVar {
    pub var: Option<VarRef>,
    pub snap: VarSnapshot,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct LoadedBlock {
    pub vars: Vec<LoadedVar>,
}

pub trait RegistryHost {
    fn read_value(&mut self, hive: &str, subkey: &[u8], name: Option<&[u8]>) -> Option<RegistryValue>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegistryValue {
    String(Vec<u8>),

    Dword(u32),
}

pub trait SaveHost {
    fn apply_event(&mut self, ev: &VmEvent);

    fn reserve(&mut self, dno: u32, var: VarRef, snap: &VarSnapshot) -> Result<(), Diag>;

    fn reserve_group(&mut self, dno: u32, ty: ElemType, group: u8, vars: &[(u16, VarSnapshot)]) -> Result<(), Diag>;

    fn flush(&mut self, file: &str) -> Result<(), Diag>;

    fn dno_limit(&self) -> u32 {
        1024
    }

    fn save_end(&mut self);

    fn load_block(&mut self, file: &str, dno: u32) -> Result<LoadedBlock, Diag>;

    fn load_mem_pack(&mut self, file: &str) -> Result<(), Diag> {
        let _ = file;
        Err(crate::diag::cmd_unimplemented(
            "LOAD",
            "the host does not implement the LOAD[FILE DNO=1024] memory pack slot",
        ))
    }

    fn save_mem(&mut self, slot: u32) -> Result<(), Diag> {
        let _ = slot;
        Err(crate::diag::cmd_unimplemented(
            "SAVE",
            "the host does not implement the SAVE[MEM] memory save slot",
        ))
    }

    fn pack_mem(&mut self) -> Result<(), Diag> {
        Err(crate::diag::cmd_unimplemented(
            "SAVE",
            "the host does not implement SAVE[MEM=99999] memory slot packing",
        ))
    }

    fn load_block_mem(&mut self, slot: u32, dno: u32) -> Result<LoadedBlock, Diag> {
        let _ = (slot, dno);
        Err(crate::diag::cmd_unimplemented(
            "LOAD",
            "the host does not implement the LOAD[MEM] memory save slot",
        ))
    }

    fn load_image_mem(&mut self, slot: u32, dno: u32) -> Result<CapturedImage, Diag> {
        let _ = (slot, dno);
        Err(crate::diag::cmd_unimplemented(
            "LOAD",
            "the host does not implement the LOAD[MEM][ID] image block",
        ))
    }

    fn reserve_image(&mut self, dno: u32, image: &CapturedImage) -> Result<(), Diag> {
        let _ = (dno, image);
        Err(crate::diag::cmd_unimplemented(
            "SAVE",
            "the host does not implement the SAVE[ID] image block",
        ))
    }

    fn load_image(&mut self, file: &str, dno: u32) -> Result<CapturedImage, Diag> {
        let _ = (file, dno);
        Err(crate::diag::cmd_unimplemented(
            "LOAD",
            "the host does not implement the LOAD[ID] image block",
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedImage {
    pub width: u32,
    pub height: u32,

    pub rgba: Vec<u8>,
}

impl CapturedImage {
    pub fn len_bytes(&self) -> usize {
        self.width as usize * self.height as usize * 4
    }
}
