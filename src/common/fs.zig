//! Shared filesystem path utilities.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;
const Io = std.Io;

/// Validates that `path` is absolute and points to an existing directory on the host filesystem,
/// returning its canonicalized path allocated with `allocator`, or `null` if invalid or non-existent.
pub fn resolveDirectoryPath(allocator: Allocator, io: Io, path: []const u8) Allocator.Error!?[]u8 {
    if (!std.fs.path.isAbsolute(path)) return null;
    var dir = Io.Dir.openDirAbsolute(io, path, .{}) catch return null;
    defer dir.close(io);

    var buf: [Io.Dir.max_path_bytes]u8 = undefined;
    const len = dir.realPath(io, &buf) catch return null;
    return try allocator.dupe(u8, buf[0..len]);
}

/// Resolves the host temporary directory from `environ_map`, falling back to platform defaults.
///
/// - POSIX: `TMPDIR` (if non-empty and absolute), otherwise `"/tmp"`.
/// - Windows: `TEMP`, `TMP`, `USERPROFILE\AppData\Local\Temp`, `SystemRoot\Temp`,
///   otherwise `"C:\\Windows\\Temp"`.
///
/// Always returns a caller-owned slice allocated with `allocator`.
pub fn resolveTempDir(allocator: Allocator, environ_map: ?*const std.process.Environ.Map) Allocator.Error![]u8 {
    if (builtin.os.tag == .windows) {
        if (environ_map) |map| {
            inline for (.{ "TEMP", "TMP" }) |var_name| {
                if (map.get(var_name)) |val| {
                    if (val.len > 0 and std.fs.path.isAbsolute(val)) return try allocator.dupe(u8, val);
                }
            }
            if (map.get("USERPROFILE")) |profile| {
                if (profile.len > 0 and std.fs.path.isAbsolute(profile)) {
                    return std.fs.path.join(allocator, &.{ profile, "AppData", "Local", "Temp" });
                }
            }
            if (map.get("SystemRoot")) |sys_root| {
                if (sys_root.len > 0 and std.fs.path.isAbsolute(sys_root)) {
                    return std.fs.path.join(allocator, &.{ sys_root, "Temp" });
                }
            }
        }
        return try allocator.dupe(u8, "C:\\Windows\\Temp");
    } else {
        if (environ_map) |map| {
            if (map.get("TMPDIR")) |val| {
                if (val.len > 0 and std.fs.path.isAbsolute(val)) return try allocator.dupe(u8, val);
            }
        }
        return try allocator.dupe(u8, "/tmp");
    }
}

test resolveDirectoryPath {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "sub", .default_dir);
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    // Valid directory
    {
        const resolved = (try resolveDirectoryPath(allocator, io, tmp_path)).?;
        defer allocator.free(resolved);
        try std.testing.expectEqualStrings(tmp_path, resolved);
    }

    // Relative and empty paths return null
    try std.testing.expectEqual(null, try resolveDirectoryPath(allocator, io, "relative/path"));
    try std.testing.expectEqual(null, try resolveDirectoryPath(allocator, io, ""));

    // Non-existent absolute path returns null
    {
        const missing = try std.fs.path.join(allocator, &.{ tmp_path, "does_not_exist" });
        defer allocator.free(missing);
        try std.testing.expectEqual(null, try resolveDirectoryPath(allocator, io, missing));
    }

    // Existing regular file returns null
    {
        const f = try tmp.dir.createFile(io, "not_a_dir.txt", .{});
        f.close(io);
        const file_path = try std.fs.path.join(allocator, &.{ tmp_path, "not_a_dir.txt" });
        defer allocator.free(file_path);
        try std.testing.expectEqual(null, try resolveDirectoryPath(allocator, io, file_path));
    }

    // '..' canonicalization
    {
        const uncanonical = try std.fs.path.join(allocator, &.{ tmp_path, "sub", ".." });
        defer allocator.free(uncanonical);
        const resolved = (try resolveDirectoryPath(allocator, io, uncanonical)).?;
        defer allocator.free(resolved);
        try std.testing.expectEqualStrings(tmp_path, resolved);
    }

    // Symlink canonicalization on POSIX
    if (builtin.os.tag != .windows) {
        var tmp_target = std.testing.tmpDir(.{});
        defer tmp_target.cleanup();
        const target_path = try tmp_target.parent_dir.realPathFileAlloc(io, &tmp_target.sub_path, allocator);
        defer allocator.free(target_path);

        try tmp.dir.symLink(io, target_path, "link_to_target", .{ .is_directory = true });
        const link_path = try std.fs.path.join(allocator, &.{ tmp_path, "link_to_target" });
        defer allocator.free(link_path);

        const resolved = (try resolveDirectoryPath(allocator, io, link_path)).?;
        defer allocator.free(resolved);
        try std.testing.expectEqualStrings(target_path, resolved);
    }
}

test "resolveTempDir on POSIX honors TMPDIR and falls back on null, missing, empty, or relative values" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const allocator = std.testing.allocator;

    // Null environ_map -> /tmp
    {
        const dir = try resolveTempDir(allocator, null);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("/tmp", dir);
    }

    // Custom absolute TMPDIR
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TMPDIR", "/custom/tmp/path");

        const dir = try resolveTempDir(allocator, &map);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("/custom/tmp/path", dir);
    }

    // Missing, empty, or relative TMPDIR -> /tmp
    const fallback_cases = [_]?[]const u8{ null, "", "relative/tmp", "." };
    for (fallback_cases) |maybe_tmpdir| {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        if (maybe_tmpdir) |val| try map.put("TMPDIR", val);

        const dir = try resolveTempDir(allocator, &map);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("/tmp", dir);
    }
}

test "resolveTempDir on Windows honors TEMP, TMP, USERPROFILE, SystemRoot, and fallback" {
    if (builtin.os.tag != .windows) return error.SkipZigTest;
    const allocator = std.testing.allocator;

    // Null environ_map -> C:\Windows\Temp
    {
        const dir = try resolveTempDir(allocator, null);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("C:\\Windows\\Temp", dir);
    }

    // TEMP takes precedence over TMP, USERPROFILE, SystemRoot
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TEMP", "C:\\Custom\\Temp");
        try map.put("TMP", "C:\\Custom\\Tmp");
        try map.put("USERPROFILE", "C:\\Users\\Tester");
        try map.put("SystemRoot", "C:\\Win");

        const dir = try resolveTempDir(allocator, &map);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("C:\\Custom\\Temp", dir);
    }

    // Relative/empty TEMP falls back to TMP
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TEMP", "relative\\temp");
        try map.put("TMP", "D:\\Fallback\\Tmp");

        const dir = try resolveTempDir(allocator, &map);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("D:\\Fallback\\Tmp", dir);
    }

    // Missing TEMP/TMP falls back to USERPROFILE\AppData\Local\Temp
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("USERPROFILE", "C:\\Users\\Tester");

        const dir = try resolveTempDir(allocator, &map);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("C:\\Users\\Tester\\AppData\\Local\\Temp", dir);
    }

    // Missing TEMP/TMP/USERPROFILE falls back to SystemRoot\Temp
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("SystemRoot", "D:\\Windows");

        const dir = try resolveTempDir(allocator, &map);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("D:\\Windows\\Temp", dir);
    }

    // Relative/empty values across all vars fall back to C:\Windows\Temp
    {
        var map = std.process.Environ.Map.init(allocator);
        defer map.deinit();
        try map.put("TEMP", "");
        try map.put("TMP", "rel\\tmp");
        try map.put("USERPROFILE", "rel\\profile");
        try map.put("SystemRoot", "");

        const dir = try resolveTempDir(allocator, &map);
        defer allocator.free(dir);
        try std.testing.expectEqualStrings("C:\\Windows\\Temp", dir);
    }
}
