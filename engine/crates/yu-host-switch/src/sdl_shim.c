#include <SDL2/SDL.h>
#include <switch.h>
#include <stdint.h>
#include <stddef.h>

typedef struct {
    SDL_GameController *controllers[8];
    uint32_t buttons;
    PadState pad_state;
    int controller_count;
    HidTouchScreenState touch_state;
    SDL_Rect viewport;
    int output_width;
    int output_height;
    int width;
    int height;
} YuSdlContext;

typedef struct {
    uint8_t kind;
    uint8_t code;
    uint8_t value;
    uint8_t padding;
    float x;
    float y;
} YuEvent;

static int yu_button(YuEvent *event, uint8_t code, uint8_t value) {
    event->kind = 1;
    event->code = code;
    event->value = value;
    event->x = 0.0f;
    event->y = 0.0f;
    return 1;
}

static int yu_pad_button(YuEvent *event, uint8_t button, uint8_t value) {
    event->kind = 3;
    event->code = button;
    event->value = value;
    event->x = 0.0f;
    event->y = 0.0f;
    return 1;
}

static int yu_cursor(YuEvent *event, float x, float y) {
    event->kind = 2;
    event->code = 0;
    event->value = 0;
    event->x = x;
    event->y = y;
    return 1;
}

static int yu_axis(YuEvent *event, uint8_t axis, Sint16 value) {
    event->kind = axis;
    event->code = 0;
    event->value = 0;
    event->x = value > -8000 && value < 8000
        ? 0.0f
        : value < 0 ? (float)value / 32768.0f : (float)value / 32767.0f;
    event->y = 0.0f;
    return 1;
}

static void yu_axis_latest(YuEvent *events, size_t capacity, size_t *count,
                           uint8_t axis, Sint16 value) {
    for (size_t i = 0; i < *count; ++i) {
        if (events[i].kind == axis) {
            yu_axis(&events[i], axis, value);
            return;
        }
    }
    if (*count < capacity) *count += yu_axis(&events[*count], axis, value);
}

static void yu_cursor_latest(YuEvent *events, size_t capacity, size_t *count,
                             float x, float y) {
    for (size_t i = 0; i < *count; ++i) {
        if (events[i].kind == 2) {
            yu_cursor(&events[i], x, y);
            return;
        }
    }
    if (*count < capacity) *count += yu_cursor(&events[*count], x, y);
}

static void yu_controller_added(YuSdlContext *ctx, int index) {
    if (ctx->controller_count >= 8) return;
    SDL_GameController *controller = SDL_GameControllerOpen(index);
    if (controller) {
        ctx->controllers[ctx->controller_count++] = controller;
    }
}

static void yu_controller_removed(YuSdlContext *ctx, int index) {
    for (int i = 0; i < ctx->controller_count; ++i) {
        if (SDL_GameControllerGetAttached(ctx->controllers[i])) continue;
        SDL_GameControllerClose(ctx->controllers[i]);
        ctx->controllers[i] = ctx->controllers[--ctx->controller_count];
        ctx->controllers[ctx->controller_count] = NULL;
        return;
    }
    (void)index;
}

static float yu_map_coordinate(float value, int start, int size) {
    if (size <= 0) return 0.0f;
    float mapped = (value - (float)start) / (float)size;
    if (mapped < 0.0f) return 0.0f;
    if (mapped > 1.0f) return 1.0f;
    return mapped;
}

static void yu_poll_controllers(YuSdlContext *ctx, YuEvent *events, size_t capacity, size_t *count) {
    static const HidNpadButton physical[] = {
        HidNpadButton_A, HidNpadButton_B, HidNpadButton_X, HidNpadButton_Y,
        HidNpadButton_Minus, 0, HidNpadButton_Plus, 0, 0, HidNpadButton_L,
        HidNpadButton_R, HidNpadButton_Up, HidNpadButton_Down,
        HidNpadButton_Left, HidNpadButton_Right
    };
    padUpdate(&ctx->pad_state);
    uint64_t held = padGetButtons(&ctx->pad_state);
    for (int button = 0; button <= SDL_CONTROLLER_BUTTON_DPAD_RIGHT; ++button) {
        if (*count >= capacity) return;
        uint8_t pressed = physical[button] != 0 && (held & physical[button]) != 0;
        uint32_t mask = 1u << button;
        if (pressed == ((ctx->buttons & mask) != 0)) continue;
        if (pressed) {
            ctx->buttons |= mask;
        } else {
            ctx->buttons &= ~mask;
        }
        *count += yu_pad_button(&events[*count], button, pressed);
    }
}

static void yu_touch_cursor(YuSdlContext *ctx, YuEvent *event, const HidTouchState *touch) {
    float x = yu_map_coordinate((float)touch->x, ctx->viewport.x, ctx->viewport.w);
    float y = yu_map_coordinate((float)touch->y, ctx->viewport.y, ctx->viewport.h);
    yu_cursor(event, x, y);
}

static void yu_poll_touch(YuSdlContext *ctx, YuEvent *events, size_t capacity, size_t *count) {
    HidTouchScreenState current;
    SDL_memset(&current, 0, sizeof(current));
    if (hidGetTouchScreenStates(&current, 1) == 0) return;
    HidTouchScreenState previous = ctx->touch_state;

    for (s32 i = 0; i < current.count; ++i) {
        HidTouchState *touch = &current.touches[i];
        s32 old = -1;
        for (s32 j = 0; j < previous.count; ++j) {
            if (previous.touches[j].finger_id == touch->finger_id) {
                old = j;
                break;
            }
        }
        if (old < 0) {
            if (capacity - *count < 2) break;
            yu_touch_cursor(ctx, &events[*count], touch);
            ++*count;
            *count += yu_button(&events[*count], 13, 1);
        } else if (touch->x != previous.touches[old].x || touch->y != previous.touches[old].y) {
            if (*count >= capacity) break;
            yu_touch_cursor(ctx, &events[*count], touch);
            ++*count;
        }
    }

    for (s32 i = 0; i < previous.count; ++i) {
        HidTouchState *touch = &previous.touches[i];
        int found = 0;
        for (s32 j = 0; j < current.count; ++j) {
            if (current.touches[j].finger_id == touch->finger_id) {
                found = 1;
                break;
            }
        }
        if (!found) {
            if (capacity - *count < 2) break;
            yu_touch_cursor(ctx, &events[*count], touch);
            ++*count;
            *count += yu_button(&events[*count], 13, 0);
        }
    }
    ctx->touch_state = current;
}

int yu_sdl_new(int width, int height, void **out) {
    *out = NULL;
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER | SDL_INIT_JOYSTICK | SDL_INIT_EVENTS | SDL_INIT_AUDIO) != 0) {
        return -1;
    }
    hidInitializeTouchScreen();
    YuSdlContext *ctx = SDL_calloc(1, sizeof(*ctx));
    if (!ctx) {
        return -2;
    }
    ctx->width = width;
    ctx->height = height;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&ctx->pad_state);
    ctx->output_width = 1280;
    ctx->output_height = 720;
    ctx->viewport = (SDL_Rect){160, 0, 960, 720};
    int controllers = SDL_NumJoysticks();
    for (int i = 0; i < controllers; ++i) {
        yu_controller_added(ctx, i);
    }
    *out = ctx;
    return 0;
}

void yu_sdl_destroy(void *opaque) {
    YuSdlContext *ctx = opaque;
    if (!ctx) {
        return;
    }
    for (int i = 0; i < ctx->controller_count; ++i) {
        SDL_GameControllerClose(ctx->controllers[i]);
    }
    SDL_free(ctx);
    SDL_Quit();
}

size_t yu_sdl_poll(void *opaque, YuEvent *events, size_t capacity, uint8_t *redraw) {
    YuSdlContext *ctx = opaque;
    size_t count = 0;
    *redraw = 0;
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        // Keep the refresh request even if the input queue has filled up.
        if (event.type == SDL_WINDOWEVENT || event.type == SDL_APP_DIDENTERFOREGROUND ||
            event.type == SDL_RENDER_DEVICE_RESET || event.type == SDL_RENDER_TARGETS_RESET) {
            *redraw = 1;
            continue;
        }
        if (event.type == SDL_CONTROLLERAXISMOTION) {
            if (event.caxis.axis == SDL_CONTROLLER_AXIS_LEFTX) {
                yu_axis_latest(events, capacity, &count, 5, event.caxis.value);
            } else if (event.caxis.axis == SDL_CONTROLLER_AXIS_LEFTY) {
                yu_axis_latest(events, capacity, &count, 6, event.caxis.value);
            } else if (event.caxis.axis == SDL_CONTROLLER_AXIS_RIGHTY) {
                yu_axis_latest(events, capacity, &count, 7, event.caxis.value);
            }
            continue;
        }
        if (count >= capacity) {
            if (event.type == SDL_CONTROLLERDEVICEADDED) {
                yu_controller_added(ctx, event.cdevice.which);
            } else if (event.type == SDL_CONTROLLERDEVICEREMOVED) {
                yu_controller_removed(ctx, event.cdevice.which);
            } else if (event.type == SDL_QUIT && capacity > 0) {
                events[0].kind = 0;
            }
            continue;
        }
        events[count] = (YuEvent){0};
        switch (event.type) {
        case SDL_QUIT:
            events[count].kind = 0;
            ++count;
            break;
        case SDL_CONTROLLERDEVICEADDED:
            yu_controller_added(opaque, event.cdevice.which);
            break;
        case SDL_CONTROLLERDEVICEREMOVED:
            yu_controller_removed(opaque, event.cdevice.which);
            break;
        case SDL_KEYDOWN:
        case SDL_KEYUP: {
            const uint8_t pressed = event.type == SDL_KEYDOWN;
            switch (event.key.keysym.sym) {
            case SDLK_RETURN: case SDLK_SPACE: count += yu_button(&events[count], 13, pressed); break;
            case SDLK_ESCAPE: count += yu_button(&events[count], 14, pressed); break;
            case SDLK_LCTRL: case SDLK_RCTRL: count += yu_button(&events[count], 15, pressed); break;
            case SDLK_UP: count += yu_button(&events[count], 7, pressed); break;
            case SDLK_DOWN: count += yu_button(&events[count], 8, pressed); break;
            case SDLK_LEFT: count += yu_button(&events[count], 9, pressed); break;
            case SDLK_RIGHT: count += yu_button(&events[count], 10, pressed); break;
            default: break;
            }
            break;
        }
        case SDL_MOUSEMOTION: {
            YuSdlContext *ctx = opaque;
            float x = yu_map_coordinate((float)event.motion.x, ctx->viewport.x, ctx->viewport.w);
            float y = yu_map_coordinate((float)event.motion.y, ctx->viewport.y, ctx->viewport.h);
            yu_cursor_latest(events, capacity, &count, x, y);
            break;
        }
        case SDL_MOUSEBUTTONDOWN:
        case SDL_MOUSEBUTTONUP:
            if (event.button.button == SDL_BUTTON_LEFT || event.button.button == SDL_BUTTON_RIGHT) {
                count += yu_button(&events[count], event.button.button == SDL_BUTTON_LEFT ? 13 : 14,
                                   event.type == SDL_MOUSEBUTTONDOWN);
            }
            break;
        default:
            break;
        }
    }
    yu_poll_touch(ctx, events, capacity, &count);
    yu_poll_controllers(ctx, events, capacity, &count);
    return count;
}

const char *yu_sdl_error(void) {
    return SDL_GetError();
}

int yu_sdl_audio_open(SDL_AudioDeviceID *out, void *userdata,
                      void (*callback)(void *, Uint8 *, int)) {
    SDL_AudioSpec desired;
    SDL_AudioSpec obtained;
    SDL_memset(&desired, 0, sizeof(desired));
    SDL_memset(&obtained, 0, sizeof(obtained));
    desired.freq = 48000;
    desired.format = AUDIO_S16SYS;
    desired.channels = 2;
    desired.samples = 1024;
    desired.userdata = userdata;
    desired.callback = callback;
    SDL_AudioDeviceID device = SDL_OpenAudioDevice(NULL, 0, &desired, &obtained, 0);
    if (device == 0) return -1;
    if (obtained.freq != 48000 || obtained.format != AUDIO_S16SYS || obtained.channels != 2) {
        SDL_CloseAudioDevice(device);
        return -2;
    }
    SDL_PauseAudioDevice(device, 0);
    *out = device;
    return 0;
}

void yu_sdl_audio_close(SDL_AudioDeviceID device) {
    SDL_CloseAudioDevice(device);
}
