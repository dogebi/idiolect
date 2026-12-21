use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

#[repr(C)]
pub struct sqlite3 {
    _private: [u8; 0],
}

#[repr(C)]
pub struct sqlite3_stmt {
    _private: [u8; 0],
}

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
const SQLITE_OPEN_FULLMUTEX: c_int = 0x0001_0000;

fn sqlite_transient() -> Option<unsafe extern "C" fn(*mut c_void)> {
    // SQLITE_TRANSIENT is ((sqlite3_destructor_type)-1)
    Some(unsafe { std::mem::transmute::<isize, unsafe extern "C" fn(*mut c_void)>(-1) })
}

// macOS/Linux: link against the system libsqlite3 (unchanged from upstream).
// Windows: resolve the same symbols at runtime from `sqlite3.dll` (if shipped next
// to the app) or the inbox `winsqlite3.dll` (Windows 10/11), keeping the crate
// dependency-free and avoiding the need for a sqlite3 import library at link time.
#[cfg(not(windows))]
mod sys {
    use std::os::raw::{c_char, c_int, c_void};

    use super::{sqlite3, sqlite3_stmt};

    #[link(name = "sqlite3")]
    extern "C" {
        pub fn sqlite3_open_v2(
            filename: *const c_char,
            ppDb: *mut *mut sqlite3,
            flags: c_int,
            zVfs: *const c_char,
        ) -> c_int;
        pub fn sqlite3_close(db: *mut sqlite3) -> c_int;
        pub fn sqlite3_errmsg(db: *mut sqlite3) -> *const c_char;
        pub fn sqlite3_exec(
            db: *mut sqlite3,
            sql: *const c_char,
            callback: *const c_void,
            arg: *mut c_void,
            errmsg: *mut *mut c_char,
        ) -> c_int;
        pub fn sqlite3_free(ptr: *mut c_void);
        pub fn sqlite3_prepare_v2(
            db: *mut sqlite3,
            zSql: *const c_char,
            nByte: c_int,
            ppStmt: *mut *mut sqlite3_stmt,
            pzTail: *mut *const c_char,
        ) -> c_int;
        pub fn sqlite3_step(stmt: *mut sqlite3_stmt) -> c_int;
        pub fn sqlite3_finalize(stmt: *mut sqlite3_stmt) -> c_int;
        pub fn sqlite3_bind_text(
            stmt: *mut sqlite3_stmt,
            idx: c_int,
            val: *const c_char,
            len: c_int,
            destructor: Option<unsafe extern "C" fn(*mut c_void)>,
        ) -> c_int;
        pub fn sqlite3_bind_int64(stmt: *mut sqlite3_stmt, idx: c_int, val: i64) -> c_int;
        pub fn sqlite3_bind_double(stmt: *mut sqlite3_stmt, idx: c_int, val: f64) -> c_int;
        pub fn sqlite3_bind_null(stmt: *mut sqlite3_stmt, idx: c_int) -> c_int;
        pub fn sqlite3_column_type(stmt: *mut sqlite3_stmt, iCol: c_int) -> c_int;
        pub fn sqlite3_column_int64(stmt: *mut sqlite3_stmt, iCol: c_int) -> i64;
        pub fn sqlite3_column_double(stmt: *mut sqlite3_stmt, iCol: c_int) -> f64;
        pub fn sqlite3_column_text(stmt: *mut sqlite3_stmt, iCol: c_int) -> *const c_char;
        pub fn sqlite3_last_insert_rowid(db: *mut sqlite3) -> i64;
    }

    pub fn ensure_available() -> Result<(), String> {
        Ok(())
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::{CString, OsStr};
    use std::os::raw::{c_char, c_int, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::sync::OnceLock;

    use super::{sqlite3, sqlite3_stmt};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn LoadLibraryExW(
            lpLibFileName: *const u16,
            hFile: *mut c_void,
            dwFlags: u32,
        ) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    }

    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

    type OpenV2Fn =
        unsafe extern "C" fn(*const c_char, *mut *mut sqlite3, c_int, *const c_char) -> c_int;
    type CloseFn = unsafe extern "C" fn(*mut sqlite3) -> c_int;
    type ErrMsgFn = unsafe extern "C" fn(*mut sqlite3) -> *const c_char;
    type ExecFn = unsafe extern "C" fn(
        *mut sqlite3,
        *const c_char,
        *const c_void,
        *mut c_void,
        *mut *mut c_char,
    ) -> c_int;
    type FreeFn = unsafe extern "C" fn(*mut c_void);
    type PrepareV2Fn = unsafe extern "C" fn(
        *mut sqlite3,
        *const c_char,
        c_int,
        *mut *mut sqlite3_stmt,
        *mut *const c_char,
    ) -> c_int;
    type StepFn = unsafe extern "C" fn(*mut sqlite3_stmt) -> c_int;
    type FinalizeFn = unsafe extern "C" fn(*mut sqlite3_stmt) -> c_int;
    type BindTextFn = unsafe extern "C" fn(
        *mut sqlite3_stmt,
        c_int,
        *const c_char,
        c_int,
        Option<unsafe extern "C" fn(*mut c_void)>,
    ) -> c_int;
    type BindInt64Fn = unsafe extern "C" fn(*mut sqlite3_stmt, c_int, i64) -> c_int;
    type BindDoubleFn = unsafe extern "C" fn(*mut sqlite3_stmt, c_int, f64) -> c_int;
    type BindNullFn = unsafe extern "C" fn(*mut sqlite3_stmt, c_int) -> c_int;
    type ColumnTypeFn = unsafe extern "C" fn(*mut sqlite3_stmt, c_int) -> c_int;
    type ColumnInt64Fn = unsafe extern "C" fn(*mut sqlite3_stmt, c_int) -> i64;
    type ColumnDoubleFn = unsafe extern "C" fn(*mut sqlite3_stmt, c_int) -> f64;
    type ColumnTextFn = unsafe extern "C" fn(*mut sqlite3_stmt, c_int) -> *const c_char;
    type LastInsertRowidFn = unsafe extern "C" fn(*mut sqlite3) -> i64;

    struct Api {
        open_v2: OpenV2Fn,
        close: CloseFn,
        errmsg: ErrMsgFn,
        exec: ExecFn,
        free: FreeFn,
        prepare_v2: PrepareV2Fn,
        step: StepFn,
        finalize: FinalizeFn,
        bind_text: BindTextFn,
        bind_int64: BindInt64Fn,
        bind_double: BindDoubleFn,
        bind_null: BindNullFn,
        column_type: ColumnTypeFn,
        column_int64: ColumnInt64Fn,
        column_double: ColumnDoubleFn,
        column_text: ColumnTextFn,
        last_insert_rowid: LastInsertRowidFn,
    }

    unsafe fn wide(name: &str) -> Vec<u16> {
        OsStr::new(name).encode_wide().chain(Some(0)).collect()
    }

    /// Loads a DLL from System32 only, so an unrelated `sqlite3.dll` that merely
    /// happens to sit on `PATH` can never be picked up by accident.
    unsafe fn load_system_library(name: &str) -> *mut c_void {
        let w = wide(name);
        let lib = LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
        if !lib.is_null() {
            return lib;
        }
        LoadLibraryW(w.as_ptr())
    }

    unsafe fn load_override_library(path: &str) -> *mut c_void {
        let w = wide(path);
        LoadLibraryW(w.as_ptr())
    }

    unsafe fn resolve<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let sym = GetProcAddress(lib, c_name.as_ptr());
        if sym.is_null() {
            return Err(format!("missing symbol {name}"));
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&sym))
    }

    impl Api {
        unsafe fn from_library(lib: *mut c_void) -> Result<Self, String> {
            Ok(Self {
                open_v2: resolve(lib, "sqlite3_open_v2")?,
                close: resolve(lib, "sqlite3_close")?,
                errmsg: resolve(lib, "sqlite3_errmsg")?,
                exec: resolve(lib, "sqlite3_exec")?,
                free: resolve(lib, "sqlite3_free")?,
                prepare_v2: resolve(lib, "sqlite3_prepare_v2")?,
                step: resolve(lib, "sqlite3_step")?,
                finalize: resolve(lib, "sqlite3_finalize")?,
                bind_text: resolve(lib, "sqlite3_bind_text")?,
                bind_int64: resolve(lib, "sqlite3_bind_int64")?,
                bind_double: resolve(lib, "sqlite3_bind_double")?,
                bind_null: resolve(lib, "sqlite3_bind_null")?,
                column_type: resolve(lib, "sqlite3_column_type")?,
                column_int64: resolve(lib, "sqlite3_column_int64")?,
                column_double: resolve(lib, "sqlite3_column_double")?,
                column_text: resolve(lib, "sqlite3_column_text")?,
                last_insert_rowid: resolve(lib, "sqlite3_last_insert_rowid")?,
            })
        }
    }

    static API: OnceLock<Result<Api, String>> = OnceLock::new();

    fn api_status() -> &'static Result<Api, String> {
        API.get_or_init(|| unsafe {
            // 1) Explicit override: `IDIOLECT_SQLITE_DLL=C:\path\to\sqlite3.dll`
            if let Ok(path) = std::env::var("IDIOLECT_SQLITE_DLL") {
                if !path.trim().is_empty() {
                    let lib = load_override_library(&path);
                    if lib.is_null() {
                        return Err(format!("cannot load IDIOLECT_SQLITE_DLL={path}"));
                    }
                    return Api::from_library(lib).map_err(|e| format!("{path}: {e}"));
                }
            }
            // 2) Inbox Windows SQLite (Windows 10 1709+ / Windows 11): winsqlite3.dll
            let lib = load_system_library("winsqlite3.dll");
            if lib.is_null() {
                return Err("could not load winsqlite3.dll from System32".to_string());
            }
            Api::from_library(lib).map_err(|e| format!("winsqlite3.dll: {e}"))
        })
    }

    pub fn ensure_available() -> Result<(), String> {
        api_status()
            .as_ref()
            .map(|_| ())
            .map_err(|e| format!("sqlite3 unavailable: {e}"))
    }

    fn api() -> &'static Api {
        api_status()
            .as_ref()
            .unwrap_or_else(|e| panic!("sqlite3 unavailable: {e}"))
    }

    pub unsafe fn sqlite3_open_v2(
        filename: *const c_char,
        ppDb: *mut *mut sqlite3,
        flags: c_int,
        zVfs: *const c_char,
    ) -> c_int {
        (api().open_v2)(filename, ppDb, flags, zVfs)
    }

    pub unsafe fn sqlite3_close(db: *mut sqlite3) -> c_int {
        (api().close)(db)
    }

    pub unsafe fn sqlite3_errmsg(db: *mut sqlite3) -> *const c_char {
        (api().errmsg)(db)
    }

    pub unsafe fn sqlite3_exec(
        db: *mut sqlite3,
        sql: *const c_char,
        callback: *const c_void,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int {
        (api().exec)(db, sql, callback, arg, errmsg)
    }

    pub unsafe fn sqlite3_free(ptr: *mut c_void) {
        (api().free)(ptr)
    }

    pub unsafe fn sqlite3_prepare_v2(
        db: *mut sqlite3,
        zSql: *const c_char,
        nByte: c_int,
        ppStmt: *mut *mut sqlite3_stmt,
        pzTail: *mut *const c_char,
    ) -> c_int {
        (api().prepare_v2)(db, zSql, nByte, ppStmt, pzTail)
    }

    pub unsafe fn sqlite3_step(stmt: *mut sqlite3_stmt) -> c_int {
        (api().step)(stmt)
    }

    pub unsafe fn sqlite3_finalize(stmt: *mut sqlite3_stmt) -> c_int {
        (api().finalize)(stmt)
    }

    pub unsafe fn sqlite3_bind_text(
        stmt: *mut sqlite3_stmt,
        idx: c_int,
        val: *const c_char,
        len: c_int,
        destructor: Option<unsafe extern "C" fn(*mut c_void)>,
    ) -> c_int {
        (api().bind_text)(stmt, idx, val, len, destructor)
    }

    pub unsafe fn sqlite3_bind_int64(stmt: *mut sqlite3_stmt, idx: c_int, val: i64) -> c_int {
        (api().bind_int64)(stmt, idx, val)
    }

    pub unsafe fn sqlite3_bind_double(stmt: *mut sqlite3_stmt, idx: c_int, val: f64) -> c_int {
        (api().bind_double)(stmt, idx, val)
    }

    pub unsafe fn sqlite3_bind_null(stmt: *mut sqlite3_stmt, idx: c_int) -> c_int {
        (api().bind_null)(stmt, idx)
    }

    pub unsafe fn sqlite3_column_type(stmt: *mut sqlite3_stmt, iCol: c_int) -> c_int {
        (api().column_type)(stmt, iCol)
    }

    pub unsafe fn sqlite3_column_int64(stmt: *mut sqlite3_stmt, iCol: c_int) -> i64 {
        (api().column_int64)(stmt, iCol)
    }

    pub unsafe fn sqlite3_column_double(stmt: *mut sqlite3_stmt, iCol: c_int) -> f64 {
        (api().column_double)(stmt, iCol)
    }

    pub unsafe fn sqlite3_column_text(stmt: *mut sqlite3_stmt, iCol: c_int) -> *const c_char {
        (api().column_text)(stmt, iCol)
    }

    pub unsafe fn sqlite3_last_insert_rowid(db: *mut sqlite3) -> i64 {
        (api().last_insert_rowid)(db)
    }
}

use sys::*;

const SQLITE_NULL: c_int = 5;

#[derive(Debug, Clone)]
pub enum SqlVal {
    Null,
    Int(i64),
    Real(f64),
    Text(String),
}

pub struct SqliteDb {
    db: *mut sqlite3,
}

unsafe impl Send for SqliteDb {}

impl SqliteDb {
    pub fn open(path: &str) -> Result<Self, String> {
        sys::ensure_available()?;
        let c_path = CString::new(path).map_err(|e| e.to_string())?;
        let mut db: *mut sqlite3 = ptr::null_mut();
        let rc = unsafe {
            sqlite3_open_v2(
                c_path.as_ptr(),
                &mut db,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
                ptr::null(),
            )
        };
        if rc != SQLITE_OK || db.is_null() {
            let msg = if !db.is_null() {
                let err = unsafe { CStr::from_ptr(sqlite3_errmsg(db)) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { sqlite3_close(db) };
                err
            } else {
                format!("sqlite3_open_v2 failed with code {rc}")
            };
            return Err(msg);
        }
        Ok(Self { db })
    }

    pub fn execute_batch(&self, sql: &str) -> Result<(), String> {
        let c_sql = CString::new(sql).map_err(|e| e.to_string())?;
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let rc = unsafe {
            sqlite3_exec(
                self.db,
                c_sql.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                &mut err_ptr,
            )
        };
        if rc != SQLITE_OK {
            let msg = if !err_ptr.is_null() {
                let s = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { sqlite3_free(err_ptr as *mut c_void) };
                s
            } else {
                self.last_error()
            };
            return Err(msg);
        }
        Ok(())
    }

    pub fn execute(&self, sql: &str, params: &[SqlVal]) -> Result<(), String> {
        let stmt = self.prepare_and_bind(sql, params)?;
        let rc = unsafe { sqlite3_step(stmt.raw) };
        if rc != SQLITE_DONE && rc != SQLITE_ROW {
            return Err(self.last_error());
        }
        Ok(())
    }

    pub fn query_rows<T, F>(&self, sql: &str, params: &[SqlVal], mut f: F) -> Result<Vec<T>, String>
    where
        F: FnMut(&Row) -> T,
    {
        let stmt = self.prepare_and_bind(sql, params)?;
        let mut out = Vec::new();
        loop {
            let rc = unsafe { sqlite3_step(stmt.raw) };
            if rc == SQLITE_ROW {
                let row = Row { raw: stmt.raw };
                out.push(f(&row));
            } else if rc == SQLITE_DONE {
                break;
            } else {
                return Err(self.last_error());
            }
        }
        Ok(out)
    }

    pub fn last_insert_rowid(&self) -> i64 {
        unsafe { sqlite3_last_insert_rowid(self.db) }
    }

    fn prepare_and_bind(&self, sql: &str, params: &[SqlVal]) -> Result<StmtGuard, String> {
        let mut raw: *mut sqlite3_stmt = ptr::null_mut();
        let rc = unsafe {
            sqlite3_prepare_v2(
                self.db,
                sql.as_ptr() as *const c_char,
                sql.len() as c_int,
                &mut raw,
                ptr::null_mut(),
            )
        };
        if rc != SQLITE_OK || raw.is_null() {
            return Err(self.last_error());
        }
        let guard = StmtGuard { raw };
        for (idx, val) in params.iter().enumerate() {
            let col = (idx + 1) as c_int;
            let brc = match val {
                SqlVal::Null => unsafe { sqlite3_bind_null(raw, col) },
                SqlVal::Int(v) => unsafe { sqlite3_bind_int64(raw, col, *v) },
                SqlVal::Real(v) => unsafe { sqlite3_bind_double(raw, col, *v) },
                SqlVal::Text(s) => unsafe {
                    sqlite3_bind_text(
                        raw,
                        col,
                        s.as_ptr() as *const c_char,
                        s.len() as c_int,
                        sqlite_transient(),
                    )
                },
            };
            if brc != SQLITE_OK {
                return Err(self.last_error());
            }
        }
        Ok(guard)
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr(sqlite3_errmsg(self.db)) }
            .to_string_lossy()
            .into_owned()
    }
}

impl Drop for SqliteDb {
    fn drop(&mut self) {
        if !self.db.is_null() {
            unsafe { sqlite3_close(self.db) };
            self.db = ptr::null_mut();
        }
    }
}

struct StmtGuard {
    raw: *mut sqlite3_stmt,
}

impl Drop for StmtGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { sqlite3_finalize(self.raw) };
        }
    }
}

pub struct Row {
    raw: *mut sqlite3_stmt,
}

impl Row {
    pub fn get_i64(&self, col: c_int) -> i64 {
        unsafe { sqlite3_column_int64(self.raw, col) }
    }

    pub fn get_opt_i64(&self, col: c_int) -> Option<i64> {
        if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
            None
        } else {
            Some(self.get_i64(col))
        }
    }

    pub fn get_f32(&self, col: c_int) -> f32 {
        unsafe { sqlite3_column_double(self.raw, col) as f32 }
    }

    pub fn get_f64(&self, col: c_int) -> f64 {
        unsafe { sqlite3_column_double(self.raw, col) }
    }

    pub fn get_string(&self, col: c_int) -> String {
        let ptr = unsafe { sqlite3_column_text(self.raw, col) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
        }
    }

    pub fn get_opt_string(&self, col: c_int) -> Option<String> {
        if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
            None
        } else {
            Some(self.get_string(col))
        }
    }
}
