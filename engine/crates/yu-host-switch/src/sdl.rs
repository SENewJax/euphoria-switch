use std::ffi::{c_char, c_int, c_void, CStr};
use std::time::{Duration, Instant};

use yu_engine::engine::Engine;

use crate::input::{
    advance_pointer_axis, apply_axis_event, button_names, host_action, pad_button_code, pointer_velocity, HostAction,
    YuEvent,
};

unsafe extern "C" {
    fn yu_sdl_new(width: c_int, height: c_int, out: *mut *mut c_void) -> c_int;
    fn yu_sdl_destroy(ctx: *mut c_void);
    fn yu_sdl_poll(ctx: *mut c_void, events: *mut YuEvent, capacity: usize, redraw: *mut u8) -> usize;
    fn yu_sdl_error() -> *const c_char;
}

pub struct Display {
    ctx: *mut c_void,
    width: u32,
    height: u32,
    quit: bool,
    cursor: (i64, i64),
    pointer_subpixel: (f32, f32),
    pointer_stick: (f32, f32),
    scroll_y: f32,
    scroll_direction: i8,
    scroll_repeat: Instant,
    scroll_release: Option<&'static str>,
    pointer_updated: Instant,
    cancel_pending: bool,
}

impl Display {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        let mut ctx = std::ptr::null_mut();
        let result = unsafe { yu_sdl_new(width as c_int, height as c_int, &mut ctx) };
        if result != 0 || ctx.is_null() {
            return Err(last_error());
        }
        Ok(Self {
            ctx,
            width,
            height,
            quit: false,
            cursor: ((width / 2) as i64, (height / 2) as i64),
            pointer_subpixel: (0.0, 0.0),
            pointer_stick: (0.0, 0.0),
            scroll_y: 0.0,
            scroll_direction: 0,
            scroll_repeat: Instant::now(),
            scroll_release: None,
            pointer_updated: Instant::now(),
            cancel_pending: false,
        })
    }

    pub fn cursor_position(&self) -> (i64, i64) {
        self.cursor
    }

    pub fn quit_requested(&self) -> bool {
        self.quit
    }

    pub fn poll_events(&mut self, engine: &mut Engine) -> bool {
        let mut events = [YuEvent {
            kind: 0,
            code: 0,
            value: 0,
            _padding: 0,
            x: 0.0,
            y: 0.0,
        }; 32];
        if self.cancel_pending && !config_visible(engine) {
            self.cancel_pending = false;
        }
        let mut redraw = 0;
        let count = unsafe { yu_sdl_poll(self.ctx, events.as_mut_ptr(), events.len(), &mut redraw) };
        for event in &events[..count] {
            match event.kind {
                0 => self.quit = true,
                1 => self.handle_button(event.code, event.value, engine),
                2 => {
                    self.cursor = (
                        (event.x * (self.width - 1) as f32) as i64,
                        (event.y * (self.height - 1) as f32) as i64,
                    );
                    self.pointer_subpixel = (0.0, 0.0);
                    engine.set_cursor(self.cursor.0, self.cursor.1);
                }
                3 => {
                    let code = pad_button_code(event.code);
                    if code != 0 {
                        self.handle_button(code, event.value, engine);
                    }
                }
                5..=7 => apply_axis_event(&mut self.pointer_stick, &mut self.scroll_y, event),
                _ => {}
            }
        }
        self.move_pointer(engine);
        self.update_scroll(engine);
        redraw != 0
    }

    fn handle_button(&mut self, code: u8, value: u8, engine: &mut Engine) {
        if value != 0 {
            if config_visible(engine) {
                if code == 2 {
                    if !self.cancel_pending {
                        self.cancel_pending = true;
                        self.activate(HostAction::CloseConfig, engine);
                    }
                    return;
                }
                if code == 18 {
                    return;
                }
            }
            if let Some(action) = host_action(code) {
                self.activate(action, engine);
                return;
            }
        }
        for button in button_names(code) {
            engine.set_input(button, value != 0);
        }
    }

    fn activate(&mut self, action: HostAction, engine: &mut Engine) {
        let title = engine.script_running("scenario_start.txt");
        let task = if title { "es.IDSubTask" } else { "es.IDBtnTask" };
        let label = if action == HostAction::Config && title {
            action.title_label()
        } else {
            action.label()
        };
        if let Err(error) = engine.call_task_at_label(task, label) {
            log::warn!("game action {action:?} failed: {error}");
        }
    }

    fn move_pointer(&mut self, engine: &mut Engine) {
        let now = Instant::now();
        let elapsed = now.duration_since(self.pointer_updated).as_secs_f32().min(0.1);
        self.pointer_updated = now;
        let (dx, dy) = pointer_velocity(self.pointer_stick, elapsed);
        let (x, carry_x) = advance_pointer_axis(self.cursor.0, self.pointer_subpixel.0, dx, self.width as i64 - 1);
        let (y, carry_y) = advance_pointer_axis(self.cursor.1, self.pointer_subpixel.1, dy, self.height as i64 - 1);
        self.cursor = (x, y);
        self.pointer_subpixel = (carry_x, carry_y);
        engine.set_cursor(x, y);
    }

    fn update_scroll(&mut self, engine: &mut Engine) {
        if let Some(button) = self.scroll_release.take() {
            engine.set_input(button, false);
        }
        let direction = if self.scroll_y < -0.35 {
            -1
        } else if self.scroll_y > 0.35 {
            1
        } else {
            0
        };
        let now = Instant::now();
        if direction != self.scroll_direction {
            self.scroll_direction = direction;
            self.scroll_repeat = now;
        }
        if direction != 0 && now >= self.scroll_repeat {
            let button = if direction < 0 { "MOUSE_U" } else { "MOUSE_D" };
            engine.set_input(button, true);
            self.scroll_release = Some(button);
            self.scroll_repeat = now + Duration::from_millis(180);
        }
    }
}

fn config_visible(engine: &Engine) -> bool {
    engine.last_frame().is_some_and(|frame| {
        frame.layers.iter().any(|layer| {
            layer.visible
                && layer
                    .id
                    .as_bytes()
                    .windows(b"ES.CONFIG.".len())
                    .any(|part| part == b"ES.CONFIG.")
        })
    })
}

impl Drop for Display {
    fn drop(&mut self) {
        unsafe { yu_sdl_destroy(self.ctx) };
    }
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(yu_sdl_error()) }.to_string_lossy().into_owned()
}
