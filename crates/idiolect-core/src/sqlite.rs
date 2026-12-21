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

#[link(name = "sqlite3")]
extern "C" {
    fn sqlite3_open_v2(
        filename: *const c_char,
        ppDb: *mut *mut sqlite3,
        flags: c_int,
        zVfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close(db: *mut sqlite3) -> c_int;
    fn sqlite3_errmsg(db: *mut sqlite3) -> *const c_char;
    fn sqlite3_exec(
        db: *mut sqlite3,
        sql: *const c_char,
        callback: *const c_void,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_prepare_v2(
        db: *mut sqlite3,
        zSql: *const c_char,
        nByte: c_int,
        ppStmt: *mut *mut sqlite3_stmt,
        pzTail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_step(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_finalize(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut sqlite3_stmt,
        idx: c_int,
        val: *const c_char,
        len: c_int,
        destructor: Option<unsafe extern "C" fn(*mut c_void)>,
    ) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut sqlite3_stmt, idx: c_int, val: i64) -> c_int;
    fn sqlite3_bind_double(stmt: *mut sqlite3_stmt, idx: c_int, val: f64) -> c_int;
    fn sqlite3_bind_null(stmt: *mut sqlite3_stmt, idx: c_int) -> c_int;
    fn sqlite3_column_type(stmt: *mut sqlite3_stmt, iCol: c_int) -> c_int;
    fn sqlite3_column_int64(stmt: *mut sqlite3_stmt, iCol: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut sqlite3_stmt, iCol: c_int) -> f64;
    fn sqlite3_column_text(stmt: *mut sqlite3_stmt, iCol: c_int) -> *const c_char;
    fn sqlite3_last_insert_rowid(db: *mut sqlite3) -> i64;
}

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
