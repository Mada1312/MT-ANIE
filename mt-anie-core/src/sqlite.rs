//! Minimal direct FFI to the system libsqlite3 — the same library Python's
//! sqlite3 module links — so schema, FTS5 unicode61 tokenization, bm25
//! rank, secure_delete and interrupt semantics are identical by construction.
//! No external crates.

use crate::types::{Error, Result};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;

#[repr(C)]
pub(crate) struct Db {
    _private: [u8; 0],
}
#[repr(C)]
struct Stmt {
    _private: [u8; 0],
}

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_SCHEMA: c_int = 17;
pub(crate) const SQLITE_INTERRUPT: c_int = 9;

// Column storage classes (sqlite3_column_type).
const SQLITE_INTEGER: c_int = 1;
const SQLITE_FLOAT: c_int = 2;
const SQLITE_TEXT: c_int = 3;
const SQLITE_BLOB: c_int = 4;
// SQLITE_NULL = 5; anything not above is treated as NULL.

/// Python `sqlite3.connect(path)` default timeout is 5 seconds; the
/// busy timeout is what makes a contended writer wait instead of
/// failing immediately with "database is locked".
pub(crate) const DEFAULT_BUSY_TIMEOUT_MS: c_int = 5000;

extern "C" {
    fn sqlite3_open(filename: *const c_char, db: *mut *mut Db) -> c_int;
    fn sqlite3_close(db: *mut Db) -> c_int;
    fn sqlite3_exec(
        db: *mut Db,
        sql: *const c_char,
        callback: Option<extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int>,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_prepare_v2(
        db: *mut Db,
        sql: *const c_char,
        nbyte: c_int,
        stmt: *mut *mut Stmt,
        tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut Stmt,
        idx: c_int,
        text: *const c_char,
        n: c_int,
        destructor: *mut c_void,
    ) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut Stmt, idx: c_int, value: i64) -> c_int;
    fn sqlite3_step(stmt: *mut Stmt) -> c_int;
    fn sqlite3_reset(stmt: *mut Stmt) -> c_int;
    fn sqlite3_clear_bindings(stmt: *mut Stmt) -> c_int;
    fn sqlite3_column_count(stmt: *mut Stmt) -> c_int;
    fn sqlite3_column_type(stmt: *mut Stmt, idx: c_int) -> c_int;
    fn sqlite3_column_int64(stmt: *mut Stmt, idx: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut Stmt, idx: c_int) -> f64;
    fn sqlite3_column_text(stmt: *mut Stmt, idx: c_int) -> *const u8;
    fn sqlite3_column_blob(stmt: *mut Stmt, idx: c_int) -> *const c_void;
    fn sqlite3_column_bytes(stmt: *mut Stmt, idx: c_int) -> c_int;
    fn sqlite3_finalize(stmt: *mut Stmt) -> c_int;
    fn sqlite3_last_insert_rowid(db: *mut Db) -> i64;
    fn sqlite3_errmsg(db: *mut Db) -> *const c_char;
    fn sqlite3_busy_handler(
        db: *mut Db,
        handler: Option<extern "C" fn(*mut c_void, c_int) -> c_int>,
        arg: *mut c_void,
    ) -> c_int;
    fn sqlite3_busy_timeout(db: *mut Db, ms: c_int) -> c_int;
    fn sqlite3_libversion() -> *const c_char;
    fn sqlite3_progress_handler(
        db: *mut Db,
        n: c_int,
        handler: Option<extern "C" fn(*mut c_void) -> c_int>,
        arg: *mut c_void,
    );
}

fn transient() -> *mut c_void {
    -1isize as *mut c_void // SQLITE_TRANSIENT
}

/// Version of the actually linked system libsqlite3, e.g. "3.45.1".
/// This is the same library Python's sqlite3 module reports as
/// `sqlite3.sqlite_version` when both link the system library.
pub fn sqlite_version() -> String {
    let p = unsafe { sqlite3_libversion() };
    if p.is_null() {
        return String::new();
    }
    let mut len = 0;
    while unsafe { *p.add(len) } != 0 {
        len += 1;
    }
    String::from_utf8_lossy(unsafe {
        std::slice::from_raw_parts(p as *const u8, len)
    })
    .into_owned()
}

pub(crate) enum Param<'a> {
    Text(&'a str),
    Int(i64),
}

/// One column value with its SQLite storage class preserved, mirroring
/// what Python's sqlite3 returns (int / float / str / bytes / None).
/// TEXT is kept as raw bytes: Python raises
/// `sqlite3.OperationalError: Could not decode to UTF-8 column ...`
/// for invalid UTF-8 in a TEXT column, so decoding is strict and
/// happens in the caller, never lossy. BLOB stays distinct from TEXT
/// because Python type checks distinguish them (a blob body is not a
/// str and fails Evidence validation).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Null,
    Int(i64),
    Float(f64),
    Text(Vec<u8>),
    Blob(Vec<u8>),
}

impl Value {
    /// Strict UTF-8 decode of a TEXT value; `None` for any other
    /// storage class. Invalid UTF-8 is an error, as in Python.
    pub(crate) fn as_text(&self) -> Result<Option<&str>> {
        match self {
            Value::Text(bytes) => std::str::from_utf8(bytes)
                .map(Some)
                .map_err(|_| Error::Sqlite("Could not decode to UTF-8 column".into())),
            _ => Ok(None),
        }
    }

    pub(crate) fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    /// Python type name of the value sqlite3 would return.
    pub(crate) fn python_type_name(&self) -> &'static str {
        match self {
            Value::Null => "NoneType",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Text(_) => "str",
            Value::Blob(_) => "bytes",
        }
    }
}

pub(crate) struct Row {
    pub(crate) values: Vec<Value>,
}

pub(crate) struct Connection {
    timeout_ms: Cell<i32>,
    db: *mut Db,
    /// Prepared-statement cache keyed by SQL text. Python's sqlite3
    /// caches statements internally; without this, every insert paid
    /// a full prepare. Statements are reset and bindings cleared on
    /// reuse, finalized on drop, evicted on SQLITE_SCHEMA, and the
    /// whole cache is cleared after DDL (CREATE/DROP/ALTER).
    cache: RefCell<HashMap<String, *mut Stmt>>,
}

// One trusted Store object / SQLite connection per thread, as in Python.
impl Connection {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| Error::Sqlite("invalid path".into()))?;
        let mut db: *mut Db = ptr::null_mut();
        let rc = unsafe { sqlite3_open(cpath.as_ptr(), &mut db) };
        if rc != SQLITE_OK {
            let msg = if db.is_null() {
                "unable to open database file".to_string()
            } else {
                let m = unsafe { errmsg(db) };
                unsafe { sqlite3_close(db) };
                m
            };
            return Err(Error::Sqlite(msg));
        }
        let conn = Self {
            timeout_ms: Cell::new(0),
            db,
            cache: RefCell::new(HashMap::new()),
        };
        conn.set_busy_timeout_ms(DEFAULT_BUSY_TIMEOUT_MS)?;
        Ok(conn)
    }

    pub(crate) fn set_busy_timeout_ms(&self, ms: i32) -> Result<()> {
        let rc = unsafe { sqlite3_busy_timeout(self.db, ms) };
        if rc != SQLITE_OK {
            return Err(self.err(rc));
        }
        self.timeout_ms.set(ms.max(0));
        Ok(())
    }

    pub(crate) fn busy_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.timeout_ms.get() as u64)
    }

    /// # Safety
    /// The callback argument must live until restore_busy_timeout, and
    /// the callback must catch any panic before crossing the C boundary.
    pub(crate) unsafe fn set_busy_handler(
        &self,
        handler: extern "C" fn(*mut c_void, c_int) -> c_int,
        arg: *mut c_void,
    ) -> Result<()> {
        let rc = sqlite3_busy_handler(self.db, Some(handler), arg);
        if rc != SQLITE_OK {
            return Err(self.err(rc));
        }
        Ok(())
    }

    pub(crate) fn restore_busy_timeout(&self) -> Result<()> {
        self.set_busy_timeout_ms(self.timeout_ms.get())
    }

    fn err(&self, rc: c_int) -> Error {
        if rc == SQLITE_INTERRUPT {
            Error::Sqlite("interrupted".into())
        } else {
            Error::Sqlite(unsafe { errmsg(self.db) })
        }
    }

    pub(crate) fn exec_script(&self, sql: &str) -> Result<()> {
        // DDL can invalidate cached statements; BEGIN/COMMIT/ROLLBACK/
        // PRAGMA cannot, and clearing on those would defeat the cache.
        let upper = sql.to_ascii_uppercase();
        if upper.contains("CREATE") || upper.contains("DROP") || upper.contains("ALTER") {
            self.clear_cache();
        }
        let csql = CString::new(sql).map_err(|_| Error::Sqlite("invalid SQL".into()))?;
        let rc = unsafe {
            sqlite3_exec(self.db, csql.as_ptr(), None, ptr::null_mut(), ptr::null_mut())
        };
        if rc != SQLITE_OK {
            return Err(self.err(rc));
        }
        Ok(())
    }

    fn clear_cache(&self) {
        for (_, stmt) in self.cache.borrow_mut().drain() {
            unsafe { sqlite3_finalize(stmt) };
        }
    }

    /// Take a prepared statement for `sql` from the cache, or prepare
    /// a fresh one. The caller must return it with `checkin`.
    fn checkout(&self, sql: &str) -> Result<*mut Stmt> {
        if let Some(stmt) = self.cache.borrow_mut().remove(sql) {
            return Ok(stmt);
        }
        self.prepare(sql)
    }

    /// Return a statement to the cache after resetting it, or finalize
    /// it if it is no longer usable (`usable == false`, e.g. after
    /// SQLITE_SCHEMA) or a statement for the same SQL is already
    /// cached (re-entrant use prepared a second one).
    fn checkin(&self, sql: &str, stmt: *mut Stmt, usable: bool) {
        if !usable {
            unsafe { sqlite3_finalize(stmt) };
            return;
        }
        unsafe {
            sqlite3_reset(stmt);
            sqlite3_clear_bindings(stmt);
        }
        let mut cache = self.cache.borrow_mut();
        // Bound the cache: per-chat FTS SQL embeds the chat id, so a
        // long-lived process creating many chats could otherwise
        // accumulate statements without limit.
        if cache.len() >= 512 || cache.contains_key(sql) {
            drop(cache);
            unsafe { sqlite3_finalize(stmt) };
        } else {
            cache.insert(sql.to_string(), stmt);
        }
    }

    /// Run a statement and collect all rows with storage classes.
    /// Retries once with a fresh prepare if the schema changed under
    /// a cached statement (SQLITE_SCHEMA).
    pub(crate) fn query(&self, sql: &str, params: &[Param]) -> Result<Vec<Row>> {
        self.with_stmt(sql, params, |conn, stmt| {
            let columns = unsafe { sqlite3_column_count(stmt) }.max(0) as usize;
            let mut rows = Vec::new();
            loop {
                let rc = unsafe { sqlite3_step(stmt) };
                if rc == SQLITE_DONE {
                    break;
                }
                if rc != SQLITE_ROW {
                    return Err((rc, conn.err(rc)));
                }
                let mut values = Vec::with_capacity(columns);
                for i in 0..columns {
                    values.push(conn.column_value(stmt, i as c_int));
                }
                rows.push(Row { values });
            }
            Ok(rows)
        })
    }

    fn column_value(&self, stmt: *mut Stmt, idx: c_int) -> Value {
        match unsafe { sqlite3_column_type(stmt, idx) } {
            SQLITE_INTEGER => Value::Int(unsafe { sqlite3_column_int64(stmt, idx) }),
            SQLITE_FLOAT => Value::Float(unsafe { sqlite3_column_double(stmt, idx) }),
            SQLITE_TEXT => {
                let p = unsafe { sqlite3_column_text(stmt, idx) };
                let n = unsafe { sqlite3_column_bytes(stmt, idx) };
                if p.is_null() || n <= 0 {
                    Value::Text(Vec::new())
                } else {
                    Value::Text(
                        unsafe { std::slice::from_raw_parts(p, n as usize) }.to_vec(),
                    )
                }
            }
            SQLITE_BLOB => {
                let p = unsafe { sqlite3_column_blob(stmt, idx) } as *const u8;
                let n = unsafe { sqlite3_column_bytes(stmt, idx) };
                if p.is_null() || n <= 0 {
                    Value::Blob(Vec::new())
                } else {
                    Value::Blob(
                        unsafe { std::slice::from_raw_parts(p, n as usize) }.to_vec(),
                    )
                }
            }
            _ => Value::Null,
        }
    }

    pub(crate) fn execute(&self, sql: &str, params: &[Param]) -> Result<i64> {
        self.with_stmt(sql, params, |conn, stmt| {
            loop {
                let rc = unsafe { sqlite3_step(stmt) };
                if rc == SQLITE_DONE {
                    break;
                }
                if rc != SQLITE_ROW {
                    return Err((rc, conn.err(rc)));
                }
                // Drain any rows (e.g. INSERT ... RETURNING) so the
                // statement completes before it returns to the cache.
            }
            Ok(unsafe { sqlite3_last_insert_rowid(conn.db) })
        })
    }

    /// Checkout, bind, run, checkin; one fresh-prepare retry on
    /// SQLITE_SCHEMA (schema changed since the statement was cached).
    /// The statement is returned to the cache (or finalized) even if
    /// `run` panics, so a panic cannot leak a checked-out statement
    /// and wedge `sqlite3_close`.
    fn with_stmt<T>(
        &self,
        sql: &str,
        params: &[Param],
        mut run: impl FnMut(&Self, *mut Stmt) -> std::result::Result<T, (c_int, Error)>,
    ) -> Result<T> {
        struct Checkout<'a> {
            conn: &'a Connection,
            sql: &'a str,
            stmt: *mut Stmt,
            usable: bool,
        }
        impl Drop for Checkout<'_> {
            fn drop(&mut self) {
                self.conn.checkin(self.sql, self.stmt, self.usable);
            }
        }

        let mut attempt = 0;
        loop {
            attempt += 1;
            let mut checkout = Checkout {
                conn: self,
                sql,
                stmt: self.checkout(sql)?,
                usable: true,
            };
            let result = self
                .bind(checkout.stmt, params)
                .map_err(|e| (0, e))
                .and_then(|()| run(self, checkout.stmt));
            match result {
                Ok(v) => return Ok(v),
                Err((rc, e)) => {
                    if rc == SQLITE_SCHEMA {
                        checkout.usable = false;
                        drop(checkout);
                        if attempt == 1 {
                            self.clear_cache();
                            continue;
                        }
                    }
                    return Err(e);
                }
            }
        }
    }

    fn prepare(&self, sql: &str) -> Result<*mut Stmt> {
        let csql = CString::new(sql).map_err(|_| Error::Sqlite("invalid SQL".into()))?;
        let mut stmt: *mut Stmt = ptr::null_mut();
        let rc = unsafe {
            sqlite3_prepare_v2(self.db, csql.as_ptr(), -1, &mut stmt, ptr::null_mut())
        };
        if rc != SQLITE_OK {
            if !stmt.is_null() {
                unsafe { sqlite3_finalize(stmt) };
            }
            return Err(self.err(rc));
        }
        if stmt.is_null() {
            return Err(Error::Sqlite("empty SQL statement".into()));
        }
        Ok(stmt)
    }

    fn bind(&self, stmt: *mut Stmt, params: &[Param]) -> Result<()> {
        for (i, p) in params.iter().enumerate() {
            let rc = match p {
                Param::Text(t) => unsafe {
                    sqlite3_bind_text(
                        stmt,
                        (i + 1) as c_int,
                        t.as_ptr() as *const c_char,
                        t.len() as c_int,
                        transient(),
                    )
                },
                Param::Int(v) => unsafe { sqlite3_bind_int64(stmt, (i + 1) as c_int, *v) },
            };
            if rc != SQLITE_OK {
                return Err(self.err(rc));
            }
        }
        Ok(())
    }

    /// Install/remove the progress handler.
    ///
    /// # Safety
    /// `arg` must remain valid and exclusively owned by the handler
    /// for as long as the handler is installed, and the handler must
    /// not unwind across the C boundary (catch panics inside it).
    pub(crate) unsafe fn set_progress_handler(
        &self,
        n: c_int,
        handler: Option<extern "C" fn(*mut c_void) -> c_int>,
        arg: *mut c_void,
    ) {
        sqlite3_progress_handler(self.db, n, handler, arg)
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.clear_cache();
        unsafe { sqlite3_close(self.db) };
    }
}

unsafe fn errmsg(db: *mut Db) -> String {
    let p = sqlite3_errmsg(db);
    if p.is_null() {
        return "sqlite error".into();
    }
    let mut len = 0;
    while *p.add(len) != 0 {
        len += 1;
    }
    String::from_utf8_lossy(std::slice::from_raw_parts(p as *const u8, len)).into_owned()
}
