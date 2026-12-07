//! Que el equipo no se suspenda mientras hay un trabajo en marcha (local, por SSH o en la nube): una máquina alquilada
//! seguiría cobrando sin que la aplicación pudiera borrarla, y un entrenamiento local se quedaría congelado.
//!
//! `hold()` devuelve un `Guard`; mientras haya alguno vivo, el sistema se mantiene despierto, y al soltar el último
//! se libera, termine el trabajo como termine (también si la tarea acaba con un error o se cancela). Un fallo aquí
//! nunca para un trabajo: en el peor caso el equipo se comporta como antes. Cerrar la tapa del portátil sigue
//! suspendiéndolo.
//!
//! Windows: una única petición de energía del proceso (`PowerCreateRequest` + `PowerSetRequest(SystemRequired)`).
//! macOS: un hijo `caffeinate -i -w <pid>`. Linux: un hijo `systemd-inhibit`, si existe, cuyo comando termina solo
//! si la aplicación muere.

use std::sync::Mutex;

/// Cuántos guardas hay vivos y, en macOS y Linux, el proceso que mantiene despierto el equipo.
struct State {
    count: usize,
    #[cfg(not(windows))]
    child: Option<std::process::Child>,
}

static STATE: Mutex<State> = Mutex::new(State {
    count: 0,
    #[cfg(not(windows))]
    child: None,
});

/// Mientras exista, el equipo no se suspende por inactividad.
pub struct Guard(());

pub fn hold() -> Guard {
    // un mutex envenenado no debe tumbar nada: se sigue con el estado que tenía
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.count += 1;
    if state.count == 1 {
        platform::acquire(&mut state);
    }
    Guard(())
}

impl Drop for Guard {
    fn drop(&mut self) {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.count = state.count.saturating_sub(1);
        if state.count == 0 {
            platform::release(&mut state);
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::sync::OnceLock;

    use windows_sys::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Power::{PowerClearRequest, PowerCreateRequest, PowerSetRequest, PowerRequestSystemRequired};
    use windows_sys::Win32::System::Threading::{REASON_CONTEXT, REASON_CONTEXT_0};

    const POWER_REQUEST_CONTEXT_VERSION: u32 = 0;
    const POWER_REQUEST_CONTEXT_SIMPLE_STRING: u32 = 1;

    /// La petición de energía del proceso (un `usize` para poder guardarla en un `static`); 0 si no se pudo crear.
    fn request() -> usize {
        static HANDLE_VALUE: OnceLock<usize> = OnceLock::new();
        *HANDLE_VALUE.get_or_init(|| {
            let mut reason: Vec<u16> = "Kervyn Easy Training: entrenamiento en marcha".encode_utf16().collect();
            reason.push(0);
            let context = REASON_CONTEXT {
                Version: POWER_REQUEST_CONTEXT_VERSION,
                Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
                Reason: REASON_CONTEXT_0 { SimpleReasonString: reason.as_mut_ptr() },
            };
            // SAFETY: `context` y `reason` viven durante la llamada, que copia la cadena.
            let handle: HANDLE = unsafe { PowerCreateRequest(&context) };
            if handle.is_null() || handle == INVALID_HANDLE_VALUE { 0 } else { handle as usize }
        })
    }

    pub fn acquire(_state: &mut super::State) {
        let handle = request();
        if handle != 0 {
            // SAFETY: el manejador es válido y vive todo el proceso.
            unsafe { PowerSetRequest(handle as HANDLE, PowerRequestSystemRequired) };
        }
    }

    pub fn release(_state: &mut super::State) {
        let handle = request();
        if handle != 0 {
            // SAFETY: igual que arriba.
            unsafe { PowerClearRequest(handle as HANDLE, PowerRequestSystemRequired) };
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use std::process::Stdio;

    /// Lanza el proceso que mantiene despierto el equipo; si no existe el programa, no pasa nada.
    pub fn acquire(state: &mut super::State) {
        if state.child.is_some() {
            return;
        }
        #[cfg(target_os = "macos")]
        let mut cmd = {
            let mut cmd = crate::util::command("caffeinate");
            // -i: sin suspender por inactividad; -w: termina solo si la aplicación muere
            cmd.arg("-i").arg("-w").arg(std::process::id().to_string());
            cmd
        };
        #[cfg(not(target_os = "macos"))]
        let mut cmd = {
            let mut cmd = crate::util::command("systemd-inhibit");
            // el comando inhibido termina solo cuando muere la aplicación (si se cerrara sin soltar el guarda,
            // el bloqueo quedaría puesto hasta reiniciar); al soltar el guarda se mata `systemd-inhibit` y con él este `sh`
            let watch = format!("while kill -0 {} 2>/dev/null; do sleep 5; done", std::process::id());
            cmd.args(["--what=idle:sleep", "--mode=block", "--who=Kervyn Easy Training", "--why=Entrenamiento en marcha", "sh", "-c", &watch]);
            cmd
        };
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        // `util::command` es de tokio; `as_std_mut` da el `Command` síncrono, que no necesita un runtime
        state.child = cmd.as_std_mut().spawn().ok();
    }

    pub fn release(state: &mut super::State) {
        if let Some(mut child) = state.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
