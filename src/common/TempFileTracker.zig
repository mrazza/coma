//! Manages creation and automatic cleanup of temporary files.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const TempFileTracker = @This();

mutex: Io.Mutex = .init,
allocator: Allocator = undefined,
files: std.ArrayList([]const u8) = .empty,

/// Initializes a new standalone `TempFileTracker` using `allocator`.
pub fn init(allocator: Allocator) TempFileTracker {
    return .{
        .allocator = allocator,
    };
}

/// In-place constructor compatible with `SessionState.getOrInitState`.
pub fn initInPlace(self: *TempFileTracker, allocator: Allocator) !void {
    self.* = .init(allocator);
}

/// Thread-safely records an existing absolute file path to be deleted on `deinit`.
pub fn track(self: *TempFileTracker, io: Io, path: []const u8) Allocator.Error!void {
    std.debug.assert(std.fs.path.isAbsolute(path));
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    const owned = try self.allocator.dupe(u8, path);
    errdefer self.allocator.free(owned);
    try self.files.append(self.allocator, owned);
}

/// Creates a temporary file with the given prefix and `0o600` POSIX permissions
/// in the temp directory resolved from `environ`, writes `content`, tracks the
/// file for cleanup on `deinit`, and returns a slice pointing to the tracked
/// absolute path (valid until `deinit`).
///
/// On any write or tracking error, the created file is closed and deleted.
pub fn writeFile(self: *TempFileTracker, io: Io, environ: std.process.Environ, prefix: []const u8, content: []const u8) ![]const u8 {
    const temp_dir = try getTempDirFromEnviron(self.allocator, environ);
    defer self.allocator.free(temp_dir);

    const permissions: Io.File.Permissions = if (builtin.os.tag == .windows or std.posix.mode_t == u0)
        .default_file
    else
        .fromMode(0o600);

    for (0..16) |_| {
        var rand_bytes: [8]u8 = undefined;
        io.random(&rand_bytes);
        const rand_val = std.mem.readInt(u64, &rand_bytes, .little);

        const file_name = try std.fmt.allocPrint(self.allocator, "{s}_{x}.txt", .{ prefix, rand_val });
        defer self.allocator.free(file_name);

        const temp_path = try std.fs.path.join(self.allocator, &.{ temp_dir, file_name });
        const file = Io.Dir.createFileAbsolute(io, temp_path, .{
            .exclusive = true,
            .permissions = permissions,
        }) catch |err| switch (err) {
            error.PathAlreadyExists => {
                self.allocator.free(temp_path);
                continue;
            },
            else => |e| {
                self.allocator.free(temp_path);
                return e;
            },
        };
        errdefer self.allocator.free(temp_path);
        errdefer Io.Dir.deleteFileAbsolute(io, temp_path) catch {};
        defer file.close(io);

        var offset: u64 = 0;
        while (offset < content.len) {
            const written = try file.writePositional(io, &.{content[offset..]}, offset);
            if (written == 0) return error.WriteFailed;
            offset += written;
        }

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        try self.files.append(self.allocator, temp_path);
        return temp_path;
    }

    return error.PathAlreadyExists;
}

/// Deletes all tracked temporary files (ignoring missing files) and frees all tracked path memory.
pub fn deinit(self: *TempFileTracker, io: Io) void {
    for (self.files.items) |path| {
        Io.Dir.deleteFileAbsolute(io, path) catch {};
        self.allocator.free(path);
    }
    self.files.deinit(self.allocator);
    self.* = undefined;
}

fn getTempDirFromEnviron(allocator: Allocator, env: std.process.Environ) Allocator.Error![]const u8 {
    if (builtin.os.tag == .windows) {
        inline for (.{ "TEMP", "TMP" }) |var_name| {
            if (env.getAlloc(allocator, var_name)) |val| {
                if (val.len > 0 and std.fs.path.isAbsolute(val)) return val;
                allocator.free(val);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
        }
        if (env.getAlloc(allocator, "USERPROFILE")) |profile| {
            defer allocator.free(profile);
            if (profile.len > 0 and std.fs.path.isAbsolute(profile)) {
                return std.fs.path.join(allocator, &.{ profile, "AppData", "Local", "Temp" });
            }
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        }
        if (env.getAlloc(allocator, "SystemRoot")) |sys_root| {
            defer allocator.free(sys_root);
            if (sys_root.len > 0 and std.fs.path.isAbsolute(sys_root)) {
                return std.fs.path.join(allocator, &.{ sys_root, "Temp" });
            }
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        }
        return try allocator.dupe(u8, "C:\\Windows\\Temp");
    } else {
        if (env.getAlloc(allocator, "TMPDIR")) |val| {
            if (val.len > 0 and std.fs.path.isAbsolute(val)) return val;
            allocator.free(val);
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        }
        return try allocator.dupe(u8, "/tmp");
    }
}

test "standalone init, track, and deinit deletes tracked file without leaks" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    const file = try tmp.dir.createFile(io, "tracked.txt", .{});
    file.close(io);
    const abs_path = try std.fs.path.join(allocator, &.{ tmp_path, "tracked.txt" });
    defer allocator.free(abs_path);

    {
        var tracker = TempFileTracker.init(allocator);
        defer tracker.deinit(io);
        try tracker.track(io, abs_path);
        try Io.Dir.accessAbsolute(io, abs_path, .{});
    }

    try std.testing.expectError(error.FileNotFound, Io.Dir.accessAbsolute(io, abs_path, .{}));
}

test "deinit ignores already-deleted tracked files" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    const missing_path = try std.fs.path.join(allocator, &.{ tmp_path, "already_gone.txt" });
    defer allocator.free(missing_path);

    var tracker = TempFileTracker.init(allocator);
    try tracker.track(io, missing_path);
    tracker.deinit(io);
}

test "writeFile creates file with expected content, 0o600 permissions on POSIX, and cleans up on deinit" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const sample_content = "This is a test temporary file content.\n";
    var saved_path: []u8 = undefined;
    defer allocator.free(saved_path);

    {
        var tracker = TempFileTracker.init(allocator);
        defer tracker.deinit(io);

        const temp_path = try tracker.writeFile(io, std.testing.environ, "coma_test_file", sample_content);
        saved_path = try allocator.dupe(u8, temp_path);

        const file = try Io.Dir.openFileAbsolute(io, temp_path, .{ .mode = .read_only });
        defer file.close(io);

        var read_buf: [100]u8 = undefined;
        const slices = [_][]u8{&read_buf};
        const bytes_read = try file.readPositional(io, &slices, 0);
        try std.testing.expectEqualStrings(sample_content, read_buf[0..bytes_read]);

        if (builtin.os.tag != .windows) {
            const st = try file.stat(io);
            try std.testing.expectEqual(@as(std.posix.mode_t, 0o600), st.permissions.toMode() & 0o777);
        }
    }

    try std.testing.expectError(error.FileNotFound, Io.Dir.openFileAbsolute(io, saved_path, .{ .mode = .read_only }));
}

test "getTempDirFromEnviron on POSIX honors TMPDIR, empty fallback, missing fallback, and relative fallback" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const allocator = std.testing.allocator;

    // Custom TMPDIR
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TMPDIR", "/custom/tmp/path");
        const env: std.process.Environ = .{ .block = try map.createPosixBlock(allocator, .{}) };
        defer env.block.deinit(allocator);

        const tmp = try getTempDirFromEnviron(allocator, env);
        defer allocator.free(tmp);
        try std.testing.expectEqualStrings("/custom/tmp/path", tmp);
    }

    // Empty TMPDIR
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TMPDIR", "");
        const env: std.process.Environ = .{ .block = try map.createPosixBlock(allocator, .{}) };
        defer env.block.deinit(allocator);

        const tmp = try getTempDirFromEnviron(allocator, env);
        defer allocator.free(tmp);
        try std.testing.expectEqualStrings("/tmp", tmp);
    }

    // Missing TMPDIR
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        const env: std.process.Environ = .{ .block = try map.createPosixBlock(allocator, .{}) };
        defer env.block.deinit(allocator);

        const tmp = try getTempDirFromEnviron(allocator, env);
        defer allocator.free(tmp);
        try std.testing.expectEqualStrings("/tmp", tmp);
    }

    // Relative TMPDIR values fall back to /tmp
    inline for (.{ "relative/tmp", "." }) |rel_dir| {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TMPDIR", rel_dir);
        const env: std.process.Environ = .{ .block = try map.createPosixBlock(allocator, .{}) };
        defer env.block.deinit(allocator);

        const tmp = try getTempDirFromEnviron(allocator, env);
        defer allocator.free(tmp);
        try std.testing.expectEqualStrings("/tmp", tmp);
    }
}

test "concurrent writeFile and track are thread-safe and cleaned up on deinit" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var external_paths: [4][]u8 = undefined;
    var ext_count: usize = 0;
    defer for (external_paths[0..ext_count]) |p| allocator.free(p);

    for (0..4) |i| {
        const name = try std.fmt.allocPrint(allocator, "ext_{d}.txt", .{i});
        defer allocator.free(name);
        const f = try tmp.dir.createFile(io, name, .{});
        f.close(io);
        external_paths[i] = try std.fs.path.join(allocator, &.{ tmp_path, name });
        ext_count += 1;
    }

    var written_paths: [4]?[]u8 = @splat(null);
    defer for (written_paths) |maybe_p| {
        if (maybe_p) |p| allocator.free(p);
    };

    {
        var tracker = TempFileTracker.init(allocator);
        defer tracker.deinit(io);

        const WriterWorker = struct {
            fn run(t: *TempFileTracker, worker_io: Io, alloc: Allocator, out_path: *?[]u8) Io.Cancelable!void {
                const p = t.writeFile(worker_io, std.testing.environ, "coma_conc_test", "payload") catch unreachable;
                out_path.* = alloc.dupe(u8, p) catch unreachable;
            }
        };

        const TrackWorker = struct {
            fn run(t: *TempFileTracker, worker_io: Io, path: []const u8) Io.Cancelable!void {
                t.track(worker_io, path) catch unreachable;
            }
        };

        var group: Io.Group = .init;
        defer group.cancel(io);

        for (0..4) |i| {
            group.async(io, WriterWorker.run, .{ &tracker, io, allocator, &written_paths[i] });
            group.async(io, TrackWorker.run, .{ &tracker, io, external_paths[i] });
        }
        try group.await(io);

        for (written_paths) |maybe_p| {
            try Io.Dir.accessAbsolute(io, maybe_p.?, .{});
        }
        for (external_paths) |p| {
            try Io.Dir.accessAbsolute(io, p, .{});
        }
    }

    for (written_paths) |maybe_p| {
        try std.testing.expectError(error.FileNotFound, Io.Dir.accessAbsolute(io, maybe_p.?, .{}));
    }
    for (external_paths) |p| {
        try std.testing.expectError(error.FileNotFound, Io.Dir.accessAbsolute(io, p, .{}));
    }
}

test "writeFile honors custom TMPDIR from environ and cleans up on deinit" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var map = std.process.Environ.Map.init(allocator);
    defer map.deinit();
    try map.put("TMPDIR", tmp_path);
    const env: std.process.Environ = .{ .block = try map.createPosixBlock(allocator, .{}) };
    defer env.block.deinit(allocator);

    var saved_path: []u8 = undefined;
    defer allocator.free(saved_path);

    {
        var tracker = TempFileTracker.init(allocator);
        defer tracker.deinit(io);

        const temp_path = try tracker.writeFile(io, env, "coma_custom_env", "payload");
        saved_path = try allocator.dupe(u8, temp_path);

        try std.testing.expect(std.mem.startsWith(u8, temp_path, tmp_path));

        const file = try Io.Dir.openFileAbsolute(io, temp_path, .{ .mode = .read_only });
        defer file.close(io);

        var read_buf: [32]u8 = undefined;
        const slices = [_][]u8{&read_buf};
        const bytes_read = try file.readPositional(io, &slices, 0);
        try std.testing.expectEqualStrings("payload", read_buf[0..bytes_read]);
    }

    try std.testing.expectError(error.FileNotFound, Io.Dir.accessAbsolute(io, saved_path, .{}));
}
