//! The definition of a Tool an Agent can call.

const std = @import("std");
const llm = @import("llm");
const SessionState = @import("SessionState.zig");
const ToolCallContext = @import("ToolCallContext.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Argument = llm.types.Argument;
const ToolResult = llm.types.ToolResult;

pub const BuiltIn = @import("tool/root.zig");

/// Errors that can occur when executing or calling a tool.
pub const CallError = error{
    /// A required argument was not provided.
    RequiredArgumentMissing,
    /// An argument was provided with a type that does not match the expected type.
    ArgumentTypeMismatch,
    /// An argument was provided with a name that does not match the expected name;
    /// either an unexpected name or the order does not match.
    ArgumentMismatch,
} || std.mem.Allocator.Error || std.Io.Cancelable;

/// Intrusive interface representing a tool an Agent can call.
///
/// Implementations must embed `Tool` directly as a field in their enclosing struct and implement
/// the methods specified in `Tool.VTable`.
///
/// **Pointer Stability & Memory Safety:**
/// Implementations recover the outer struct reference using `@fieldParentPtr("tool", self)` inside
/// VTable function callbacks. Because this relies on fixed relative memory offsets, the enclosing struct
/// instance MUST NOT be copied by value or relocated in memory once a pointer to its embedded `Tool`
/// has been passed to a Session or another consumer.
///
/// **Thread Safety & Mutable State:**
/// Tools receive immutable `*const Tool` references during execution. Execution methods can be called
/// concurrently by parallel turns or simultaneous tool invocations within a single turn (e.g. via `Io.Select`).
/// Implementations should avoid casting away const-ness with `@constCast`, as doing so obscures mutability
/// and can cause undefined behavior if the tool instance is declared `const` (e.g. in read-only memory).
///
/// To manage mutable state cleanly without `@constCast`:
/// 1. **Session-scoped state:** Use `ToolCallContext.getOrInitState` to store state inside `SessionState`.
///    This isolates state to the active session (avoiding cross-session leakage). Note that multiple tool
///    calls within a single turn can execute concurrently, so any shared state accessed simultaneously
///    still requires appropriate synchronization (e.g., atomics or a mutex).
/// 2. **Tool-scoped mutable objects (Clients, Pools, Atomics):** Store a pointer to the mutable object
///    (e.g., `client: *HttpClient`, `state: *SharedState`). Because Zig's `const` is shallow, accessing
///    a pointer field through `*const Tool` yields a mutable pointer (`*T`) with zero `@constCast`.
const Tool = @This();

pub const ToolExecuteFn = *const fn (
    tool: *const Tool,
    allocator: Allocator,
    io: Io,
    call_ctx: ToolCallContext,
    args: []const Argument,
) CallError![]const u8;
pub const ToolDeinitFn = *const fn (tool: *Tool) void;

descriptor: llm.types.Tool,
vtable: *const VTable,

/// The virtual function table defining the method references used during tool execution.
pub const VTable = struct {
    /// Function to call when executing the tool.
    execute: ToolExecuteFn,

    /// Frees the resources associated with the tool.
    deinit: ?ToolDeinitFn = null,
};

/// Executes the tool with the given arguments.
///
/// `scratch` is used for transient tool execution allocations (e.g. process stdout buffers)
/// and is freed before returning.
/// `arena` owns the retained `tool_name`, `id`, and `result` slices in the returned passive
/// `ToolResult`.
/// `io` is the IO to use for the tool call.
/// `session_state` is the session-scoped state object store to use for the tool call.
/// `id` is the identifier of the tool call.
/// `args` is the list of arguments to pass to the tool function. All required arguments must be present.
/// Order is not relevant. Unexpected arguments are ignored.
pub fn execute(
    self: *const Tool,
    scratch: Allocator,
    arena: Allocator,
    io: Io,
    session_state: *SessionState,
    id: []const u8,
    args: []const Argument,
) CallError!ToolResult {
    const call_ctx: ToolCallContext = .{ .tool = self, .session_state = session_state };
    const raw_result = try self.vtable.execute(self, scratch, io, call_ctx, args);
    defer scratch.free(raw_result);

    return .{
        .tool_name = try arena.dupe(u8, self.descriptor.name),
        .id = try arena.dupe(u8, id),
        .result = try arena.dupe(u8, raw_result),
    };
}

/// Wraps an execution function into a `ToolExecuteFn` suitable for a `Tool.VTable`.
///
/// Validates at compile time that the function parameters match the tool descriptor.
/// Stateful tools that take `*const Tool` should use this function to populate
/// their `VTable.execute`.
pub fn wrapExecute(comptime descriptor: llm.types.Tool, comptime execute_fn: anytype) ToolExecuteFn {
    return comptime blk: {
        const res = makeExecuteFn(descriptor, execute_fn);
        break :blk switch (res) {
            .ok => |f| f,
            .err => |e| @compileError(e.msg),
        };
    };
}

/// Creates a Tool from a descriptor and a standalone function.
/// Tool calls will delegate to the provided function when called.
///
/// `descriptor` is the tool's descriptor defining the structure of the tool for the LLM.
/// `execute_fn` is the function to be called when the tool is executed.
///
/// The function arguments must match the descriptor parameters and be in the same order.
/// Note that array parameter elements are always non-nullable (`[]const T`, not `[]const ?T`),
/// matching `llm.types.Tool.Param.Type`.
/// The function should also take an allocator as an argument which will be used, at least,
/// to allocate its result. The allocator can be in any position provided the other arguments
/// are still in the same order as the parameters in the descriptor.
///
/// Additionally, the function can optionally accept an Io struct which represents the IO to use
/// during the tool call and/or a ToolCallContext struct.
/// The function MUST NOT accept a `*const Tool` or `*Tool` parameter. For tools with tool-level
/// state, define a custom struct embedding `tool: Tool`, use `Tool.wrapExecute` in a `Tool.VTable`,
/// and use `@fieldParentPtr`.
/// The function MUST be thread-safe as multiple calls to the tool function can occur in parallel.
///
/// The `execute_fn` should return the result of the tool call as a string and transfer
/// ownership of the memory to the caller. The result will be passed to the LLM as the
/// result of the tool call.
pub fn fromFn(comptime descriptor: llm.types.Tool, comptime execute_fn: anytype) Tool {
    if (comptime takesToolParam(@TypeOf(execute_fn))) {
        @compileError("Tool.fromFn function '" ++ descriptor.name ++ "' cannot take a *const Tool or *Tool parameter. Construct a Tool with a VTable and Tool.wrapExecute instead.");
    }

    return comptime blk: {
        const vtable: VTable = .{
            .execute = wrapExecute(descriptor, execute_fn),
            .deinit = null,
        };

        break :blk Tool{
            .descriptor = descriptor,
            .vtable = &vtable,
        };
    };
}

/// Frees the resources associated with the tool.
pub fn deinit(self: *Tool) void {
    if (self.vtable.deinit) |deinit_fn| {
        deinit_fn(self);
    }
}

const ValidationError = error{
    UnsupportedType,
    ExpectedFunctionOrPointer,
    ArgumentTypeMismatch,
    ArgumentCountMismatch,
    DuplicateParameterName,
    ReturnTypeMismatch,
};

const ValidationErr = struct {
    code: ValidationError,
    msg: []const u8,
};

const ValidationResult = union(enum) {
    ok: ToolExecuteFn,
    err: ValidationErr,
};

fn takesToolParam(comptime FnType: type) bool {
    const fn_info = switch (@typeInfo(FnType)) {
        .@"fn" => |info| info,
        .pointer => |ptr_info| switch (@typeInfo(ptr_info.child)) {
            .@"fn" => |info| info,
            else => return false,
        },
        else => return false,
    };
    inline for (fn_info.param_types) |maybe_T| {
        if (maybe_T) |T| {
            if (T == *const Tool or T == *Tool) {
                return true;
            }
        }
    }
    return false;
}

fn joinParamPath(comptime prefix: []const u8, comptime name: []const u8) []const u8 {
    return if (prefix.len == 0) name else prefix ++ "." ++ name;
}

fn validateUniqueTypeNames(comptime param_type: llm.types.Tool.Param.Type, comptime path: []const u8) ?ValidationErr {
    return switch (param_type) {
        .string, .integer, .float, .boolean, .enumeration => null,
        .array => |elem_type| validateUniqueTypeNames(elem_type.*, path ++ "[]"),
        .object => |props| validateUniqueParamNames(props, path),
        .any_of => |variants| blk: {
            for (variants) |variant| {
                if (validateUniqueTypeNames(variant, path)) |err| break :blk err;
            }
            break :blk null;
        },
    };
}

fn validateUniqueParamNames(comptime params: []const llm.types.Tool.Param, comptime prefix: []const u8) ?ValidationErr {
    for (params, 0..) |p1, i| {
        for (params[i + 1 ..]) |p2| {
            if (std.mem.eql(u8, p1.name, p2.name)) {
                return .{
                    .code = ValidationError.DuplicateParameterName,
                    .msg = "Duplicate parameter name: " ++ joinParamPath(prefix, p1.name),
                };
            }
        }
        if (validateUniqueTypeNames(p1.type, joinParamPath(prefix, p1.name))) |err| {
            return err;
        }
    }
    return null;
}

fn describeParamType(comptime param_type: llm.types.Tool.Param.Type, comptime required: bool) []const u8 {
    const inner = switch (param_type) {
        .string, .enumeration => "[]const u8",
        .integer => "i64",
        .float => "f64",
        .boolean => "bool",
        .array => "[]const <element>",
        .object => |props| if (props.len == 0) "[]const Argument or struct {}" else "struct matching object properties",
        .any_of => "Argument.Value",
    };
    return if (required) inner else "?" ++ inner;
}

fn typeMismatchErr(
    comptime tool_name: []const u8,
    comptime param_path: []const u8,
    comptime expected: []const u8,
    comptime ActualType: type,
) ValidationErr {
    return .{
        .code = ValidationError.ArgumentTypeMismatch,
        .msg = "Argument type mismatch in tool " ++ tool_name ++ " for argument " ++
            param_path ++ ": expected " ++ expected ++ " but got " ++ @typeName(ActualType),
    };
}

fn validateEnumValues(comptime values: []const []const u8, comptime tool_name: []const u8, comptime param_path: []const u8) ?ValidationErr {
    if (values.len == 0) {
        return .{
            .code = ValidationError.UnsupportedType,
            .msg = "Enumeration parameter must define at least one value (tool: " ++ tool_name ++ ", param: " ++ param_path ++ ")",
        };
    }
    for (values, 0..) |v1, i| {
        for (values[i + 1 ..]) |v2| {
            if (std.mem.eql(u8, v1, v2)) {
                return .{
                    .code = ValidationError.UnsupportedType,
                    .msg = "Duplicate enumeration value '" ++ v1 ++ "' (tool: " ++ tool_name ++ ", param: " ++ param_path ++ ")",
                };
            }
        }
    }
    return null;
}

fn containsString(comptime haystack: []const []const u8, comptime needle: []const u8) bool {
    for (haystack) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn containsStringRuntime(haystack: []const []const u8, needle: []const u8) bool {
    for (haystack) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn validateTypeSchema(
    comptime param_type: llm.types.Tool.Param.Type,
    comptime tool_name: []const u8,
    comptime param_path: []const u8,
) ?ValidationErr {
    return switch (param_type) {
        .string, .integer, .float, .boolean => null,
        .enumeration => |values| validateEnumValues(values, tool_name, param_path),
        .array => |elem_type| validateTypeSchema(elem_type.*, tool_name, param_path ++ "[]"),
        .object => |props| blk: {
            for (props) |prop| {
                if (validateTypeSchema(prop.type, tool_name, joinParamPath(param_path, prop.name))) |err| {
                    break :blk err;
                }
            }
            break :blk null;
        },
        .any_of => |variants| blk: {
            if (variants.len == 0) {
                break :blk .{
                    .code = ValidationError.UnsupportedType,
                    .msg = "any_of parameter must define at least one variant (tool: " ++ tool_name ++ ", param: " ++ param_path ++ ")",
                };
            }
            for (variants) |variant| {
                if (validateTypeSchema(variant, tool_name, param_path)) |err| break :blk err;
            }
            break :blk null;
        },
    };
}

fn validateParamType(
    comptime tool_name: []const u8,
    comptime param_path: []const u8,
    comptime param_type: llm.types.Tool.Param.Type,
    comptime required: bool,
    comptime ParamType: type,
) ?ValidationErr {
    const param_info = @typeInfo(ParamType);
    const InnerT = if (!required) blk: {
        if (param_info != .optional) {
            return typeMismatchErr(tool_name, param_path, describeParamType(param_type, false), ParamType);
        }
        break :blk param_info.optional.child;
    } else blk: {
        if (param_info == .optional) {
            return typeMismatchErr(tool_name, param_path, describeParamType(param_type, true), ParamType);
        }
        break :blk ParamType;
    };

    switch (param_type) {
        .string => if (InnerT != []const u8) {
            return typeMismatchErr(tool_name, param_path, describeParamType(param_type, required), ParamType);
        },
        .integer => if (InnerT != i64) {
            return typeMismatchErr(tool_name, param_path, describeParamType(param_type, required), ParamType);
        },
        .float => if (InnerT != f64) {
            return typeMismatchErr(tool_name, param_path, describeParamType(param_type, required), ParamType);
        },
        .boolean => if (InnerT != bool) {
            return typeMismatchErr(tool_name, param_path, describeParamType(param_type, required), ParamType);
        },
        .enumeration => |values| {
            if (validateEnumValues(values, tool_name, param_path)) |err| return err;
            if (InnerT == []const u8) return null;

            const inner_info = @typeInfo(InnerT);
            if (inner_info != .@"enum") {
                return typeMismatchErr(tool_name, param_path, "[]const u8 or matching enum", ParamType);
            }
            const enum_names = inner_info.@"enum".field_names;
            if (enum_names.len != values.len) {
                return typeMismatchErr(tool_name, param_path, "enum matching descriptor values", ParamType);
            }
            for (enum_names) |field_name| {
                if (!containsString(values, field_name)) {
                    return typeMismatchErr(tool_name, param_path, "enum matching descriptor values", ParamType);
                }
            }
        },
        .array => |elem_type| {
            const inner_info = @typeInfo(InnerT);
            if (inner_info != .pointer) {
                return typeMismatchErr(tool_name, param_path, describeParamType(param_type, required), ParamType);
            }
            const ptr = inner_info.pointer;
            if (ptr.size != .slice or !ptr.attrs.@"const" or ptr.attrs.@"volatile" or ptr.attrs.@"allowzero" or ptr.sentinel_ptr != null) {
                return typeMismatchErr(tool_name, param_path, "[]const <element>", ParamType);
            }
            return validateParamType(tool_name, param_path ++ "[]", elem_type.*, true, ptr.child);
        },
        .object => |properties| {
            if (properties.len == 0) {
                if (InnerT == []const Argument) return null;
                const inner_info = @typeInfo(InnerT);
                if (inner_info != .@"struct" or inner_info.@"struct".is_tuple or inner_info.@"struct".field_names.len != 0) {
                    return typeMismatchErr(tool_name, param_path, describeParamType(param_type, required), ParamType);
                }
                return null;
            }

            const inner_info = @typeInfo(InnerT);
            if (inner_info != .@"struct" or inner_info.@"struct".is_tuple) {
                return typeMismatchErr(tool_name, param_path, describeParamType(param_type, required), ParamType);
            }
            if (inner_info.@"struct".field_names.len != properties.len) {
                return typeMismatchErr(tool_name, param_path, "struct matching object properties", ParamType);
            }
            for (properties) |prop| {
                if (!@hasField(InnerT, prop.name)) {
                    return typeMismatchErr(tool_name, joinParamPath(param_path, prop.name), describeParamType(prop.type, prop.required), ParamType);
                }
                const FieldT = @FieldType(InnerT, prop.name);
                if (validateParamType(tool_name, joinParamPath(param_path, prop.name), prop.type, prop.required, FieldT)) |err| {
                    return err;
                }
            }
        },
        .any_of => |variants| {
            if (validateTypeSchema(.{ .any_of = variants }, tool_name, param_path)) |err| return err;
            if (InnerT != Argument.Value) {
                return typeMismatchErr(tool_name, param_path, describeParamType(param_type, required), ParamType);
            }
        },
    }

    return null;
}

fn typeNeedsArena(comptime param_type: llm.types.Tool.Param.Type) bool {
    return switch (param_type) {
        .string, .integer, .float, .boolean, .enumeration, .any_of => false,
        .array => true,
        .object => |properties| blk: {
            for (properties) |prop| {
                if (typeNeedsArena(prop.type)) break :blk true;
            }
            break :blk false;
        },
    };
}

fn matchesParamType(param_type: llm.types.Tool.Param.Type, value: Argument.Value) bool {
    return switch (param_type) {
        .string => value == .string,
        .integer => value == .integer,
        .float => value == .float or value == .integer,
        .boolean => value == .boolean,
        .enumeration => |values| value == .string and containsStringRuntime(values, value.string),
        .array => |elem_type| blk: {
            if (value != .array) break :blk false;
            for (value.array) |elem| {
                if (!matchesParamType(elem_type.*, elem)) break :blk false;
            }
            break :blk true;
        },
        .object => |properties| blk: {
            if (value != .object) break :blk false;
            if (properties.len == 0) break :blk true;
            for (properties) |prop| {
                if (findArgument(value.object, prop.name)) |arg| {
                    if (arg.value == .null) {
                        if (prop.required) break :blk false;
                    } else if (!matchesParamType(prop.type, arg.value)) {
                        break :blk false;
                    }
                } else if (prop.required) {
                    break :blk false;
                }
            }
            break :blk true;
        },
        .any_of => |variants| blk: {
            for (variants) |variant| {
                if (matchesParamType(variant, value)) break :blk true;
            }
            break :blk false;
        },
    };
}

fn descriptorNeedsArena(comptime descriptor: llm.types.Tool) bool {
    for (descriptor.parameters) |param| {
        if (typeNeedsArena(param.type)) return true;
    }
    return false;
}

/// Decodes a runtime `Argument.Value` into the comptime-validated Zig `TargetType`.
///
/// Slice containers for `.array` parameters are allocated from `arena`; string slices
/// and freeform `[]const Argument` slices borrow directly from `value`.
fn decodeValue(
    comptime param_type: llm.types.Tool.Param.Type,
    comptime required: bool,
    comptime TargetType: type,
    arena: Allocator,
    value: Argument.Value,
) CallError!TargetType {
    if (comptime !required) {
        if (value == .null) return null;
        const InnerT = @typeInfo(TargetType).optional.child;
        return try decodeValue(param_type, true, InnerT, arena, value);
    }

    if (value == .null) return CallError.ArgumentTypeMismatch;

    return switch (param_type) {
        .string => if (value == .string) value.string else CallError.ArgumentTypeMismatch,
        .integer => if (value == .integer) value.integer else CallError.ArgumentTypeMismatch,
        .float => switch (value) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => CallError.ArgumentTypeMismatch,
        },
        .boolean => if (value == .boolean) value.boolean else CallError.ArgumentTypeMismatch,
        .enumeration => |values| blk: {
            if (value != .string) return CallError.ArgumentTypeMismatch;
            const s = value.string;
            if (comptime TargetType == []const u8) {
                for (values) |allowed| {
                    if (std.mem.eql(u8, allowed, s)) break :blk s;
                }
                return CallError.ArgumentTypeMismatch;
            }
            break :blk std.meta.stringToEnum(TargetType, s) orelse return CallError.ArgumentTypeMismatch;
        },
        .array => |elem_type| blk: {
            if (value != .array) return CallError.ArgumentTypeMismatch;
            const ElemT = @typeInfo(TargetType).pointer.child;
            const out = try arena.alloc(ElemT, value.array.len);
            for (value.array, 0..) |elem, i| {
                out[i] = try decodeValue(elem_type.*, true, ElemT, arena, elem);
            }
            break :blk out;
        },
        .object => |properties| blk: {
            if (value != .object) return CallError.ArgumentTypeMismatch;
            if (comptime TargetType == []const Argument) {
                break :blk value.object;
            }
            var out: TargetType = undefined;
            inline for (properties) |prop| {
                const FieldT = @FieldType(TargetType, prop.name);
                if (findArgument(value.object, prop.name)) |arg| {
                    @field(out, prop.name) = try decodeValue(prop.type, prop.required, FieldT, arena, arg.value);
                } else {
                    if (comptime prop.required) return CallError.RequiredArgumentMissing;
                    if (comptime @typeInfo(FieldT) != .optional) unreachable;
                    @field(out, prop.name) = null;
                }
            }
            break :blk out;
        },
        .any_of => |variants| blk: {
            for (variants) |variant| {
                if (matchesParamType(variant, value)) break :blk value;
            }
            return CallError.ArgumentTypeMismatch;
        },
    };
}

/// Looks up an argument by name using a linear search.
///
/// A linear search is preferred over a hash map lookup here because:
/// 1. The number of arguments passed to a tool call is typically very small (usually < 10).
/// 2. It avoids the overhead and memory allocations of initializing a HashMap.
/// 3. It prevents potential OutOfMemory errors during argument lookup.
inline fn findArgument(args: []const Argument, name: []const u8) ?*const Argument {
    for (args) |*arg| {
        if (std.mem.eql(u8, arg.name, name)) {
            return arg;
        }
    }
    return null;
}

fn makeExecuteFn(comptime descriptor: llm.types.Tool, comptime execute_fn: anytype) ValidationResult {
    const FnType = @TypeOf(execute_fn);
    const fn_info = switch (@typeInfo(FnType)) {
        .@"fn" => |info| info,
        .pointer => |ptr_info| switch (@typeInfo(ptr_info.child)) {
            .@"fn" => |info| info,
            else => return .{ .err = .{ .code = ValidationError.ExpectedFunctionOrPointer, .msg = "Expected function or function pointer" } },
        },
        else => return .{ .err = .{ .code = ValidationError.ExpectedFunctionOrPointer, .msg = "Expected function or function pointer" } },
    };

    const return_type = fn_info.return_type.?;
    const payload_type = switch (@typeInfo(return_type)) {
        .error_union => |err_union| err_union.payload,
        else => return_type,
    };
    if (payload_type != []const u8) return .{ .err = .{ .code = ValidationError.ReturnTypeMismatch, .msg = "Function return type must be a string." } };

    if (comptime validateUniqueParamNames(descriptor.parameters, "")) |dup_err| {
        return .{ .err = dup_err };
    }

    const types = comptime blk: {
        var param_idx: usize = 0;
        const descriptor_params = descriptor.parameters;
        var result_types: [fn_info.param_types.len]type = undefined;
        for (fn_info.param_types, 0..) |maybe_param_type, i| {
            const param_type = maybe_param_type.?;
            result_types[i] = param_type;

            if (param_type == Allocator or param_type == Io or param_type == ToolCallContext or param_type == *const Tool) {
                // Environment parameter
            } else if (param_type == *Tool) {
                return .{ .err = .{
                    .code = ValidationError.UnsupportedType,
                    .msg = "Tool execution function parameter cannot be '*Tool'. Use '*const Tool' instead, as tools receive immutable references during execution.",
                } };
            } else {
                if (param_idx >= descriptor_params.len) {
                    return .{ .err = .{ .code = ValidationError.ArgumentCountMismatch, .msg = "More arguments in function than descriptor." } };
                }

                const curr_param = descriptor_params[param_idx];
                if (validateParamType(descriptor.name, curr_param.name, curr_param.type, curr_param.required, param_type)) |val_err| {
                    return .{ .err = val_err };
                }
                param_idx += 1;
            }
        }

        if (param_idx < descriptor_params.len) {
            return .{ .err = .{ .code = ValidationError.ArgumentCountMismatch, .msg = "Fewer arguments in function than descriptor." } };
        }
        break :blk result_types;
    };

    const TupleType = @Tuple(&types);
    const needs_arena = comptime descriptorNeedsArena(descriptor);
    return .{
        .ok = struct {
            pub fn call(tool: *const Tool, allocator: Allocator, io: Io, call_ctx: ToolCallContext, input_args: []const Argument) CallError![]const u8 {
                var arg_arena = if (comptime needs_arena) std.heap.ArenaAllocator.init(allocator) else {};
                defer if (comptime needs_arena) arg_arena.deinit();
                const decode_alloc = if (comptime needs_arena) arg_arena.allocator() else allocator;

                var args: TupleType = undefined;
                comptime var descriptor_idx: usize = 0;
                inline for (0..fn_info.param_types.len) |func_idx| {
                    const T = types[func_idx];
                    if (comptime T == Allocator) {
                        args[func_idx] = allocator;
                    } else if (comptime T == Io) {
                        args[func_idx] = io;
                    } else if (comptime T == ToolCallContext) {
                        args[func_idx] = call_ctx;
                    } else if (comptime T == *const Tool) {
                        args[func_idx] = tool;
                    } else {
                        const curr_descriptor = comptime descriptor.parameters[descriptor_idx];
                        descriptor_idx += 1;
                        if (findArgument(input_args, curr_descriptor.name)) |argument| {
                            args[func_idx] = try decodeValue(curr_descriptor.type, curr_descriptor.required, T, decode_alloc, argument.value);
                        } else {
                            if (comptime curr_descriptor.required) return CallError.RequiredArgumentMissing;
                            if (comptime @typeInfo(@TypeOf(args[func_idx])) != .optional) unreachable;
                            args[func_idx] = null;
                        }
                    }
                }

                return @call(.auto, execute_fn, args);
            }
        }.call,
    };
}

test takesToolParam {
    const S = struct {
        fn fConstTool(_: *const Tool) void {}
        fn fTool(_: *Tool) void {}
        fn fStateless(_: Allocator, _: i64) void {}
    };
    try std.testing.expect(takesToolParam(@TypeOf(S.fConstTool)));
    try std.testing.expect(takesToolParam(@TypeOf(S.fTool)));
    try std.testing.expect(!takesToolParam(@TypeOf(S.fStateless)));
}

test fromFn {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const tool_descriptor: llm.types.Tool = .{
        .name = "example_function",
        .description = "An example function that takes two arguments",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "The first argument to the function",
                .type = .integer,
                .required = true,
            },
            .{
                .name = "arg2",
                .description = "The second argument to the function",
                .type = .string,
                .required = true,
            },
        },
    };
    const tool_impl = struct {
        pub fn example_function(_: Allocator, arg1: i64, arg2: []const u8) ![]const u8 {
            return try std.fmt.allocPrint(allocator, "{d}{s}", .{ arg1, arg2 });
        }
    };
    const tool = comptime fromFn(tool_descriptor, tool_impl.example_function);

    const args = [_]Argument{
        .{ .name = "arg1", .value = .{ .integer = 12 } },
        .{ .name = "arg2", .value = .{ .string = "hello" } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const result = try tool.execute(allocator, arena.allocator(), io, &session_state, "123", &args);

    try std.testing.expectEqualStrings("example_function", result.tool_name);
    try std.testing.expectEqualStrings("123", result.id);
    try std.testing.expectEqualStrings("12hello", result.result);
}

test "stateful tool with @fieldParentPtr" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const tool_descriptor: llm.types.Tool = .{
        .name = "example_context_function",
        .description = "An example function that takes context and two arguments",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "The first argument to the function",
                .type = .integer,
                .required = true,
            },
            .{
                .name = "arg2",
                .description = "The second argument to the function",
                .type = .string,
                .required = true,
            },
        },
    };
    const StatefulTool = struct {
        tool: Tool,
        prefix: []const u8,

        const vtable: Tool.VTable = .{
            .execute = Tool.wrapExecute(tool_descriptor, run),
        };

        fn run(tool: *const Tool, alloc: Allocator, arg1: i64, arg2: []const u8) ![]const u8 {
            const self: *const @This() = @fieldParentPtr("tool", tool);
            return try std.fmt.allocPrint(alloc, "{s}{d}{s}", .{ self.prefix, arg1, arg2 });
        }
    };
    const stateful_tool = StatefulTool{
        .tool = .{
            .descriptor = tool_descriptor,
            .vtable = &StatefulTool.vtable,
        },
        .prefix = "ctx-",
    };

    const args = [_]Argument{
        .{ .name = "arg1", .value = .{ .integer = 12 } },
        .{ .name = "arg2", .value = .{ .string = "hello" } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const result = try stateful_tool.tool.execute(allocator, arena.allocator(), io, &session_state, "123", &args);

    try std.testing.expectEqualStrings("example_context_function", result.tool_name);
    try std.testing.expectEqualStrings("123", result.id);
    try std.testing.expectEqualStrings("ctx-12hello", result.result);
}

test "makeExecuteFn - ExpectedFunctionOrPointer" {
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{},
    };
    const res = comptime makeExecuteFn(desc, 42);
    try std.testing.expectEqual(ValidationError.ExpectedFunctionOrPointer, res.err.code);
}

test "makeExecuteFn - ArgumentTypeMismatch" {
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .integer,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(arg1: []const u8) ![]const u8 {
            return arg1;
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, res.err.code);
    try std.testing.expectEqualStrings("Argument type mismatch in tool test_tool for argument arg1: expected i64 but got []const u8", res.err.msg);
}

test "makeExecuteFn - ArgumentCountMismatch (too many arguments)" {
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{},
    };
    const Impl = struct {
        pub fn run(arg1: i64) ![]const u8 {
            _ = arg1;
            return "";
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expectEqual(ValidationError.ArgumentCountMismatch, res.err.code);
    try std.testing.expectEqualStrings("More arguments in function than descriptor.", res.err.msg);
}

test "makeExecuteFn - ArgumentCountMismatch (too few arguments)" {
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .integer,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run() ![]const u8 {
            return "";
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expectEqual(ValidationError.ArgumentCountMismatch, res.err.code);
    try std.testing.expectEqualStrings("Fewer arguments in function than descriptor.", res.err.msg);
}

test "makeExecuteFn - array type mismatch" {
    const array_inner_type: llm.types.Tool.Param.Type = .integer;
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .{ .array = &array_inner_type },
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(arg1: []const u8) ![]const u8 {
            return arg1;
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, res.err.code);
}

test "makeExecuteFn - array rejects mutable and sentinel slices" {
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "items",
                .description = "desc",
                .type = .{ .array = &.integer },
                .required = true,
            },
        },
    };
    const MutableImpl = struct {
        pub fn run(_: []i64) ![]const u8 {
            return "";
        }
    };
    const SentinelImpl = struct {
        pub fn run(_: [:0]const i64) ![]const u8 {
            return "";
        }
    };
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(desc, MutableImpl.run)).err.code);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(desc, SentinelImpl.run)).err.code);
}

test "makeExecuteFn - ReturnTypeMismatch" {
    const array_inner_type: llm.types.Tool.Param.Type = .integer;
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .{ .array = &array_inner_type },
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(_: []const u8) !i32 {
            return 10;
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expectEqual(ValidationError.ReturnTypeMismatch, res.err.code);
    try std.testing.expectEqualStrings("Function return type must be a string.", res.err.msg);
}

test "makeExecuteFn - argument optionals OK" {
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = false,
            },
        },
    };
    const Impl = struct {
        pub fn run(optional: ?[]const u8) ![]const u8 {
            if (optional) |val| return val;
            return "";
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expect(res == .ok);
}

test "makeExecuteFn - argument optional in descriptor, required in fn" {
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = false,
            },
        },
    };
    const Impl = struct {
        pub fn run(required: []const u8) ![]const u8 {
            return required;
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, res.err.code);
    try std.testing.expectEqualStrings("Argument type mismatch in tool test_tool for argument arg1: expected ?[]const u8 but got []const u8", res.err.msg);
}

test "makeExecuteFn - argument required in descriptor, optional in fn" {
    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(optional: ?[]const u8) ![]const u8 {
            if (optional) |val| return val;
            return "";
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, res.err.code);
    try std.testing.expectEqualStrings("Argument type mismatch in tool test_tool for argument arg1: expected []const u8 but got ?[]const u8", res.err.msg);
}

test execute {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: []const u8) ![]const u8 {
            return try allocator.dupe(u8, arg1);
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{
        .{
            .name = "arg1",
            .value = .{ .string = "value" },
        },
    };
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args);

    try std.testing.expectEqualStrings("test_tool", result.tool_name);
    try std.testing.expectEqualStrings("id", result.id);
    try std.testing.expectEqualStrings("value", result.result);
}

test "execute - unknown argument" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: []const u8) ![]const u8 {
            return try allocator.dupe(u8, arg1);
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{
        .{
            .name = "unknown",
            .value = .{ .string = "value" },
        },
    };
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    try std.testing.expectError(CallError.RequiredArgumentMissing, tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args));
}

test "execute - extra argument ignored" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: []const u8) ![]const u8 {
            return try allocator.dupe(u8, arg1);
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{
        .{
            .name = "arg1",
            .value = .{ .string = "value1" },
        },
        .{
            .name = "arg2",
            .value = .{ .string = "value2" },
        },
    };
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args);
    try std.testing.expectEqualStrings("value1", result.result);
}

test "execute - missing required argument" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: []const u8) ![]const u8 {
            return try allocator.dupe(u8, arg1);
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{};
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    try std.testing.expectError(CallError.RequiredArgumentMissing, tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args));
}

test "execute - missing optional argument" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = false,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: ?[]const u8) ![]const u8 {
            if (arg1 != null) return allocator.dupe(u8, arg1.?);
            return allocator.dupe(u8, "default");
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{};
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args);

    try std.testing.expectEqualStrings("test_tool", result.tool_name);
    try std.testing.expectEqualStrings("id", result.id);
    try std.testing.expectEqualStrings("default", result.result);
}

test "execute - optional argument provided" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = false,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: ?[]const u8) ![]const u8 {
            if (arg1 != null) return allocator.dupe(u8, arg1.?);
            return allocator.dupe(u8, "default");
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{
        .{ .name = "arg1", .value = .{ .string = "provided" } },
    };
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args);

    try std.testing.expectEqualStrings("test_tool", result.tool_name);
    try std.testing.expectEqualStrings("id", result.id);
    try std.testing.expectEqualStrings("provided", result.result);
}

test "execute - argument type mismatch" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: []const u8) ![]const u8 {
            return try allocator.dupe(u8, arg1);
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{
        .{
            .name = "arg1",
            .value = .{ .integer = 10 },
        },
    };
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args));
}

test "execute - no Allocator parameter" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const tool_descriptor: llm.types.Tool = .{
        .name = "no_allocator_func",
        .description = "Takes two arguments, no allocator in parameter signature",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "The first argument",
                .type = .string,
                .required = true,
            },
        },
    };
    const tool_impl = struct {
        pub fn no_allocator_func(arg1: []const u8) ![]const u8 {
            return allocator.dupe(u8, arg1);
        }
    };
    const tool = comptime fromFn(tool_descriptor, tool_impl.no_allocator_func);

    const args = [_]Argument{
        .{ .name = "arg1", .value = .{ .string = "hello" } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const result = try tool.execute(allocator, arena.allocator(), io, &session_state, "abc", &args);

    try std.testing.expectEqualStrings("no_allocator_func", result.tool_name);
    try std.testing.expectEqualStrings("abc", result.id);
    try std.testing.expectEqualStrings("hello", result.result);
}

test "execute - Allocator as middle/last parameter" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const tool_descriptor: llm.types.Tool = .{
        .name = "middle_last_allocator_func",
        .description = "Takes three arguments, allocator is at the middle/end",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "The first argument",
                .type = .integer,
                .required = true,
            },
            .{
                .name = "arg2",
                .description = "The second argument",
                .type = .string,
                .required = true,
            },
        },
    };
    const tool_impl = struct {
        pub fn middle_last_allocator_func(arg1: i64, tool_allocator: Allocator, arg2: []const u8) ![]const u8 {
            return try std.fmt.allocPrint(tool_allocator, "middle-{d}-{s}", .{ arg1, arg2 });
        }
    };
    const tool = comptime fromFn(tool_descriptor, tool_impl.middle_last_allocator_func);

    const args = [_]Argument{
        .{ .name = "arg1", .value = .{ .integer = 99 } },
        .{ .name = "arg2", .value = .{ .string = "test" } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const result = try tool.execute(allocator, arena.allocator(), io, &session_state, "xyz", &args);

    try std.testing.expectEqualStrings("middle_last_allocator_func", result.tool_name);
    try std.testing.expectEqualStrings("xyz", result.id);
    try std.testing.expectEqualStrings("middle-99-test", result.result);
}

test "execute - multiple Allocator parameters" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const tool_descriptor: llm.types.Tool = .{
        .name = "multi_allocator_func",
        .description = "Takes multiple allocator arguments",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "The first argument",
                .type = .integer,
                .required = true,
            },
        },
    };
    const tool_impl = struct {
        pub fn multi_allocator_func(alloc1: Allocator, arg1: i64, alloc2: Allocator) ![]const u8 {
            if (alloc1.ptr != alloc2.ptr) return error.OutOfMemory;
            return try std.fmt.allocPrint(alloc1, "multi-{d}", .{arg1});
        }
    };
    const tool = comptime fromFn(tool_descriptor, tool_impl.multi_allocator_func);

    const args = [_]Argument{
        .{ .name = "arg1", .value = .{ .integer = 7 } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const result = try tool.execute(allocator, arena.allocator(), io, &session_state, "multi", &args);

    try std.testing.expectEqualStrings("multi_allocator_func", result.tool_name);
    try std.testing.expectEqualStrings("multi", result.id);
    try std.testing.expectEqualStrings("multi-7", result.result);
}

test "execute - Io parameter" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const tool_descriptor: llm.types.Tool = .{
        .name = "io_func",
        .description = "Takes io and arguments",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "The first argument",
                .type = .string,
                .required = true,
            },
        },
    };
    const tool_impl = struct {
        pub fn io_func(tool_io: Io, tool_allocator: Allocator, arg1: []const u8) ![]const u8 {
            _ = tool_io;
            return try std.fmt.allocPrint(tool_allocator, "io-{s}", .{arg1});
        }
    };
    const tool = comptime fromFn(tool_descriptor, tool_impl.io_func);

    const args = [_]Argument{
        .{ .name = "arg1", .value = .{ .string = "test" } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const result = try tool.execute(allocator, arena.allocator(), io, &session_state, "io-test", &args);

    try std.testing.expectEqualStrings("io_func", result.tool_name);
    try std.testing.expectEqualStrings("io-test", result.id);
    try std.testing.expectEqualStrings("io-test", result.result);
}

test "execute - multiple Io parameters" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const tool_descriptor: llm.types.Tool = .{
        .name = "multi_io_func",
        .description = "Takes multiple io arguments",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "The first argument",
                .type = .integer,
                .required = true,
            },
        },
    };
    const tool_impl = struct {
        pub fn multi_io_func(io1: Io, arg1: i64, io2: Io, tool_allocator: Allocator) ![]const u8 {
            _ = io1;
            _ = io2;
            return try std.fmt.allocPrint(tool_allocator, "multi-io-{d}", .{arg1});
        }
    };
    const tool = comptime fromFn(tool_descriptor, tool_impl.multi_io_func);

    const args = [_]Argument{
        .{ .name = "arg1", .value = .{ .integer = 77 } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const result = try tool.execute(allocator, arena.allocator(), io, &session_state, "multi-io", &args);

    try std.testing.expectEqualStrings("multi_io_func", result.tool_name);
    try std.testing.expectEqualStrings("multi-io", result.id);
    try std.testing.expectEqualStrings("multi-io-77", result.result);
}

test "execute - inject *const Tool with wrapExecute" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "tool_ptr_test",
        .description = "desc",
        .parameters = &.{},
    };
    const Impl = struct {
        fn run(tool: *const Tool, alloc: Allocator) ![]const u8 {
            return try alloc.dupe(u8, tool.descriptor.name);
        }
    };
    const vtable: Tool.VTable = .{
        .execute = Tool.wrapExecute(desc, Impl.run),
    };
    const tool = Tool{
        .descriptor = desc,
        .vtable = &vtable,
    };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const res = try tool.execute(allocator, arena.allocator(), io, &session_state, "id", &.{});
    try std.testing.expectEqualStrings("tool_ptr_test", res.result);
}

test "execute with ToolCallContext" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const CounterState = struct {
        count: i64,
        fn initFn(self: *@This(), _: Allocator) !void {
            self.count = 0;
        }
    };

    const tool_descriptor: llm.types.Tool = .{
        .name = "counter_tool",
        .description = "Increments counter in SessionState",
        .parameters = &.{
            .{
                .name = "increment",
                .type = .integer,
                .required = true,
                .description = "amount to increment",
            },
        },
    };

    const tool_impl = struct {
        pub fn increment(alloc: Allocator, call_ctx: ToolCallContext, inc: i64) CallError![]const u8 {
            const counter = call_ctx.getOrInitState(CounterState, CounterState.initFn) catch return error.OutOfMemory;
            counter.count += inc;
            return try std.fmt.allocPrint(alloc, "Count: {d}", .{counter.count});
        }
        pub fn read_const(alloc: Allocator, call_ctx: ToolCallContext, inc: i64) CallError![]const u8 {
            const count = if (call_ctx.getState(CounterState)) |c| c.count else 0;
            return try std.fmt.allocPrint(alloc, "ConstCount: {d}", .{count + inc});
        }
    };

    const args = [_]Argument{.{ .name = "increment", .value = .{ .integer = 5 } }};

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const tool_inc = fromFn(tool_descriptor, tool_impl.increment);
    const res1 = try tool_inc.execute(allocator, arena.allocator(), io, &session_state, "id1", &args);
    try std.testing.expectEqualStrings("Count: 5", res1.result);

    const res2 = try tool_inc.execute(allocator, arena.allocator(), io, &session_state, "id2", &args);
    try std.testing.expectEqualStrings("Count: 10", res2.result);

    const tool_read = fromFn(tool_descriptor, tool_impl.read_const);
    const res3 = try tool_read.execute(allocator, arena.allocator(), io, &session_state, "id3", &args);
    try std.testing.expectEqualStrings("ConstCount: 15", res3.result);
}

test "custom VTable implementation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "custom_vtable_tool",
        .description = "desc",
        .parameters = &.{},
    };

    const CustomTool = struct {
        tool: Tool,
        calls: *std.atomic.Value(usize),
        deinited: *bool,

        const vtable: Tool.VTable = .{
            .execute = executeFn,
            .deinit = deinitFn,
        };

        fn initTool(self: *@This(), calls: *std.atomic.Value(usize), deinited: *bool) void {
            self.* = .{
                .tool = .{
                    .descriptor = desc,
                    .vtable = &vtable,
                },
                .calls = calls,
                .deinited = deinited,
            };
        }

        fn executeFn(tool: *const Tool, alloc: Allocator, _: Io, _: ToolCallContext, _: []const Argument) Tool.CallError![]const u8 {
            const self: *const @This() = @fieldParentPtr("tool", tool);
            _ = self.calls.fetchAdd(1, .monotonic);
            return try alloc.dupe(u8, "custom vtable called");
        }

        fn deinitFn(tool: *Tool) void {
            const self: *const @This() = @fieldParentPtr("tool", tool);
            self.deinited.* = true;
        }
    };

    var calls = std.atomic.Value(usize).init(0);
    var deinited = false;
    var custom: CustomTool = undefined;
    custom.initTool(&calls, &deinited);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const res = try custom.tool.execute(allocator, arena.allocator(), io, &session_state, "id_vtable", &.{});

    try std.testing.expectEqual(@as(usize, 1), calls.load(.monotonic));
    try std.testing.expectEqualStrings("custom vtable called", res.result);

    try std.testing.expect(!deinited);
    custom.tool.deinit();
    try std.testing.expect(deinited);
}

test "makeExecuteFn rejects *Tool parameter" {
    const desc: llm.types.Tool = .{
        .name = "mut_tool_test",
        .description = "desc",
        .parameters = &.{},
    };
    const Impl = struct {
        fn run(_: *Tool) ![]const u8 {
            return "";
        }
    };
    const res = comptime makeExecuteFn(desc, Impl.run);
    try std.testing.expectEqual(ValidationError.UnsupportedType, res.err.code);
    try std.testing.expectEqualStrings("Tool execution function parameter cannot be '*Tool'. Use '*const Tool' instead, as tools receive immutable references during execution.", res.err.msg);
}

test "Tool.deinit on Tool.fromFn is safe no-op" {
    const descriptor: llm.types.Tool = .{
        .name = "test_init_deinit",
        .description = "test init deinit",
        .parameters = &.{},
    };
    const tool_impl = struct {
        pub fn run(_: Allocator) ![]const u8 {
            return "";
        }
    };

    var tool = Tool.fromFn(descriptor, tool_impl.run);
    tool.deinit();
}

test "makeExecuteFn - object validation rules" {
    // Empty object allows []const Argument and struct {}, rejects other types.
    const empty_desc: llm.types.Tool = .{
        .name = "empty_obj_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "meta",
                .description = "desc",
                .type = .{ .object = &.{} },
                .required = true,
            },
        },
    };
    const FreeformImpl = struct {
        pub fn run(_: []const Argument) ![]const u8 {
            return "";
        }
    };
    const EmptyStructImpl = struct {
        pub fn run(_: struct {}) ![]const u8 {
            return "";
        }
    };
    const WrongEmptyImpl = struct {
        pub fn run(arg1: []const u8) ![]const u8 {
            return arg1;
        }
    };
    const NonEmptyStructImpl = struct {
        pub fn run(_: struct { a: i64 }) ![]const u8 {
            return "";
        }
    };
    try std.testing.expect((comptime makeExecuteFn(empty_desc, FreeformImpl.run)) == .ok);
    try std.testing.expect((comptime makeExecuteFn(empty_desc, EmptyStructImpl.run)) == .ok);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(empty_desc, WrongEmptyImpl.run)).err.code);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(empty_desc, NonEmptyStructImpl.run)).err.code);

    // Structured object (properties.len > 0) requires a matching non-tuple struct (Option A).
    const struct_desc: llm.types.Tool = .{
        .name = "struct_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "cfg",
                .description = "desc",
                .type = .{ .object = &.{
                    .{ .name = "host", .description = "host", .type = .string, .required = true },
                    .{ .name = "port", .description = "port", .type = .integer, .required = false },
                } },
                .required = true,
            },
        },
    };
    const GoodCfg = struct { port: ?i64, host: []const u8 }; // Order-independent.
    const MissingField = struct { host: []const u8 };
    const ExtraField = struct { host: []const u8, port: ?i64, extra: bool };
    const WrongOptionality = struct { host: []const u8, port: i64 };
    const TupleCfg = struct { []const u8, ?i64 };

    try std.testing.expect((comptime makeExecuteFn(struct_desc, struct {
        pub fn run(_: GoodCfg) ![]const u8 {
            return "";
        }
    }.run)) == .ok);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(struct_desc, FreeformImpl.run)).err.code);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(struct_desc, struct {
        pub fn run(_: MissingField) ![]const u8 {
            return "";
        }
    }.run)).err.code);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(struct_desc, struct {
        pub fn run(_: ExtraField) ![]const u8 {
            return "";
        }
    }.run)).err.code);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(struct_desc, struct {
        pub fn run(_: WrongOptionality) ![]const u8 {
            return "";
        }
    }.run)).err.code);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(struct_desc, struct {
        pub fn run(_: TupleCfg) ![]const u8 {
            return "";
        }
    }.run)).err.code);
}

test "makeExecuteFn - enum validation and duplicate nested names" {
    const Color = enum { red, green, blue };
    const WrongCount = enum { red, green };
    const WrongName = enum { red, green, yellow };

    const enum_desc: llm.types.Tool = .{
        .name = "enum_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "color",
                .description = "desc",
                .type = .{ .enumeration = &.{ "blue", "red", "green" } },
                .required = true,
            },
        },
    };
    try std.testing.expect((comptime makeExecuteFn(enum_desc, struct {
        pub fn run(_: []const u8) ![]const u8 {
            return "";
        }
    }.run)) == .ok);
    try std.testing.expect((comptime makeExecuteFn(enum_desc, struct {
        pub fn run(_: Color) ![]const u8 {
            return "";
        }
    }.run)) == .ok);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(enum_desc, struct {
        pub fn run(_: WrongCount) ![]const u8 {
            return "";
        }
    }.run)).err.code);
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(enum_desc, struct {
        pub fn run(_: WrongName) ![]const u8 {
            return "";
        }
    }.run)).err.code);

    const dup_nested_desc: llm.types.Tool = .{
        .name = "dup_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "items",
                .description = "desc",
                .type = .{ .array = &.{ .object = &.{
                    .{ .name = "id", .description = "first", .type = .integer, .required = true },
                    .{ .name = "id", .description = "dup", .type = .string, .required = true },
                } } },
                .required = true,
            },
        },
    };
    const dup_res = comptime makeExecuteFn(dup_nested_desc, struct {
        pub fn run(_: []const Argument) ![]const u8 {
            return "";
        }
    }.run);
    try std.testing.expectEqual(ValidationError.DuplicateParameterName, dup_res.err.code);
    try std.testing.expectEqualStrings("Duplicate parameter name: items[].id", dup_res.err.msg);
}

test "execute - arrays, nested structs, enums, and int-to-float coercion" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const Priority = enum { low, high };
    const TagItem = struct {
        label: []const u8,
        weight: f64,
        note: ?[]const u8,
    };
    const desc: llm.types.Tool = .{
        .name = "complex_tool",
        .description = "desc",
        .parameters = &.{
            .{ .name = "priority", .description = "priority", .type = .{ .enumeration = &.{ "low", "high" } }, .required = true },
            .{ .name = "mode", .description = "mode", .type = .{ .enumeration = &.{ "fast", "safe" } }, .required = true },
            .{ .name = "matrix", .description = "2d array", .type = .{ .array = &.{ .array = &.integer } }, .required = true },
            .{ .name = "items", .description = "items", .type = .{ .array = &.{ .object = &.{
                .{ .name = "label", .description = "label", .type = .string, .required = true },
                .{ .name = "weight", .description = "weight", .type = .float, .required = true },
                .{ .name = "note", .description = "note", .type = .string, .required = false },
            } } }, .required = true },
            .{ .name = "meta", .description = "freeform", .type = .{ .object = &.{} }, .required = true },
            .{ .name = "empty", .description = "empty struct", .type = .{ .object = &.{} }, .required = true },
            .{ .name = "ratio", .description = "ratio", .type = .float, .required = true },
        },
    };
    const Impl = struct {
        pub fn run(
            alloc: Allocator,
            priority: Priority,
            mode: []const u8,
            matrix: []const []const i64,
            items: []const TagItem,
            meta: []const Argument,
            empty: struct {},
            ratio: f64,
        ) ![]const u8 {
            _ = empty;
            var sum: i64 = 0;
            for (matrix) |row| {
                for (row) |v| sum += v;
            }
            return try std.fmt.allocPrint(alloc, "{s}:{s}:{d}:{s}:{d:.1}:{s}:{d}:{d:.1}", .{
                @tagName(priority),
                mode,
                sum,
                items[0].label,
                items[0].weight,
                items[0].note orelse "none",
                meta.len,
                ratio,
            });
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);

    const args = [_]Argument{
        .{ .name = "priority", .value = .{ .string = "high" } },
        .{ .name = "mode", .value = .{ .string = "fast" } },
        .{ .name = "matrix", .value = .{ .array = &.{
            .{ .array = &.{ .{ .integer = 1 }, .{ .integer = 2 } } },
            .{ .array = &.{.{ .integer = 3 }} },
        } } },
        .{ .name = "items", .value = .{ .array = &.{
            .{ .object = &.{
                .{ .name = "label", .value = .{ .string = "alpha" } },
                .{ .name = "weight", .value = .{ .integer = 4 } },
                .{ .name = "ignored_extra", .value = .{ .boolean = true } },
            } },
            .{ .object = &.{
                .{ .name = "label", .value = .{ .string = "beta" } },
                .{ .name = "weight", .value = .{ .float = 1.5 } },
                .{ .name = "note", .value = .null },
            } },
        } } },
        .{ .name = "meta", .value = .{ .object = &.{
            .{ .name = "k", .value = .{ .string = "v" } },
        } } },
        .{ .name = "empty", .value = .{ .object = &.{
            .{ .name = "extra", .value = .{ .integer = 9 } },
        } } },
        .{ .name = "ratio", .value = .{ .integer = 2 } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const result = try tool.execute(allocator, arena.allocator(), io, &session_state, "tc-1", &args);
    try std.testing.expectEqualStrings("high:fast:6:alpha:4.0:none:1:2.0", result.result);
}

test "execute - complex param runtime error paths" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const Item = struct { name: []const u8, count: i64 };
    const desc: llm.types.Tool = .{
        .name = "err_tool",
        .description = "desc",
        .parameters = &.{
            .{ .name = "mode", .description = "mode", .type = .{ .enumeration = &.{ "a", "b" } }, .required = true },
            .{ .name = "item", .description = "item", .type = .{ .object = &.{
                .{ .name = "name", .description = "name", .type = .string, .required = true },
                .{ .name = "count", .description = "count", .type = .integer, .required = true },
            } }, .required = true },
            .{ .name = "nums", .description = "nums", .type = .{ .array = &.integer }, .required = true },
        },
    };
    const tool = Tool.fromFn(desc, struct {
        pub fn run(alloc: Allocator, _: []const u8, _: Item, _: []const i64) ![]const u8 {
            return alloc.dupe(u8, "ok");
        }
    }.run);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    // Invalid enum value.
    try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(allocator, arena.allocator(), io, &session_state, "id", &.{
        .{ .name = "mode", .value = .{ .string = "invalid" } },
        .{ .name = "item", .value = .{ .object = &.{
            .{ .name = "name", .value = .{ .string = "x" } },
            .{ .name = "count", .value = .{ .integer = 1 } },
        } } },
        .{ .name = "nums", .value = .{ .array = &.{} } },
    }));

    // Missing required nested field.
    try std.testing.expectError(CallError.RequiredArgumentMissing, tool.execute(allocator, arena.allocator(), io, &session_state, "id", &.{
        .{ .name = "mode", .value = .{ .string = "a" } },
        .{ .name = "item", .value = .{ .object = &.{
            .{ .name = "name", .value = .{ .string = "x" } },
        } } },
        .{ .name = "nums", .value = .{ .array = &.{} } },
    }));

    // Null for required nested field.
    try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(allocator, arena.allocator(), io, &session_state, "id", &.{
        .{ .name = "mode", .value = .{ .string = "a" } },
        .{ .name = "item", .value = .{ .object = &.{
            .{ .name = "name", .value = .null },
            .{ .name = "count", .value = .{ .integer = 1 } },
        } } },
        .{ .name = "nums", .value = .{ .array = &.{} } },
    }));

    // Wrong array element type.
    try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(allocator, arena.allocator(), io, &session_state, "id", &.{
        .{ .name = "mode", .value = .{ .string = "a" } },
        .{ .name = "item", .value = .{ .object = &.{
            .{ .name = "name", .value = .{ .string = "x" } },
            .{ .name = "count", .value = .{ .integer = 1 } },
        } } },
        .{ .name = "nums", .value = .{ .array = &.{.{ .string = "bad" }} } },
    }));

    // Primitive passed where object is expected.
    try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(allocator, arena.allocator(), io, &session_state, "id", &.{
        .{ .name = "mode", .value = .{ .string = "a" } },
        .{ .name = "item", .value = .{ .integer = 42 } },
        .{ .name = "nums", .value = .{ .array = &.{} } },
    }));

    // Primitive passed where array is expected.
    try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(allocator, arena.allocator(), io, &session_state, "id", &.{
        .{ .name = "mode", .value = .{ .string = "a" } },
        .{ .name = "item", .value = .{ .object = &.{
            .{ .name = "name", .value = .{ .string = "x" } },
            .{ .name = "count", .value = .{ .integer = 1 } },
        } } },
        .{ .name = "nums", .value = .{ .string = "not-an-array" } },
    }));
}

test "makeExecuteFn - rejects empty and duplicate enum definitions" {
    const empty_enum_desc: llm.types.Tool = .{
        .name = "empty_enum_tool",
        .description = "desc",
        .parameters = &.{
            .{ .name = "mode", .description = "mode", .type = .{ .enumeration = &.{} }, .required = true },
        },
    };
    const dup_enum_desc: llm.types.Tool = .{
        .name = "dup_enum_tool",
        .description = "desc",
        .parameters = &.{
            .{ .name = "mode", .description = "mode", .type = .{ .enumeration = &.{ "a", "b", "a" } }, .required = true },
        },
    };
    const Impl = struct {
        pub fn run(_: []const u8) ![]const u8 {
            return "";
        }
    };

    try std.testing.expectEqual(ValidationError.UnsupportedType, (comptime makeExecuteFn(empty_enum_desc, Impl.run)).err.code);
    try std.testing.expectEqual(ValidationError.UnsupportedType, (comptime makeExecuteFn(dup_enum_desc, Impl.run)).err.code);
}

test "execute - empty containers and optional nested structs/arrays" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const OptCfg = struct { label: []const u8 };
    const desc: llm.types.Tool = .{
        .name = "opt_container_tool",
        .description = "desc",
        .parameters = &.{
            .{ .name = "nums", .description = "nums", .type = .{ .array = &.integer }, .required = true },
            .{ .name = "meta", .description = "meta", .type = .{ .object = &.{} }, .required = true },
            .{ .name = "cfg", .description = "cfg", .type = .{ .object = &.{
                .{ .name = "label", .description = "label", .type = .string, .required = true },
            } }, .required = false },
            .{ .name = "tags", .description = "tags", .type = .{ .array = &.string }, .required = false },
        },
    };
    const tool = Tool.fromFn(desc, struct {
        pub fn run(
            alloc: Allocator,
            nums: []const i64,
            meta: []const Argument,
            cfg: ?OptCfg,
            tags: ?[]const []const u8,
        ) ![]const u8 {
            return std.fmt.allocPrint(alloc, "{d}:{d}:{s}:{d}", .{
                nums.len,
                meta.len,
                if (cfg) |c| c.label else "null",
                if (tags) |t| t.len else 99,
            });
        }
    }.run);

    // Empty containers with optional nested params omitted.
    {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const res = try tool.execute(allocator, arena.allocator(), io, &session_state, "id-1", &.{
            .{ .name = "nums", .value = .{ .array = &.{} } },
            .{ .name = "meta", .value = .{ .object = &.{} } },
        });
        try std.testing.expectEqualStrings("0:0:null:99", res.result);
    }

    // Optional nested params explicitly null.
    {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const res = try tool.execute(allocator, arena.allocator(), io, &session_state, "id-2", &.{
            .{ .name = "nums", .value = .{ .array = &.{} } },
            .{ .name = "meta", .value = .{ .object = &.{} } },
            .{ .name = "cfg", .value = .null },
            .{ .name = "tags", .value = .null },
        });
        try std.testing.expectEqualStrings("0:0:null:99", res.result);
    }

    // Optional nested params provided (including empty array).
    {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const res = try tool.execute(allocator, arena.allocator(), io, &session_state, "id-3", &.{
            .{ .name = "nums", .value = .{ .array = &.{} } },
            .{ .name = "meta", .value = .{ .object = &.{} } },
            .{ .name = "cfg", .value = .{ .object = &.{.{ .name = "label", .value = .{ .string = "ok" } }} } },
            .{ .name = "tags", .value = .{ .array = &.{} } },
        });
        try std.testing.expectEqualStrings("0:0:ok:0", res.result);
    }
}

test "execute - nested array decoding OOM cleanup" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "oom_array_tool",
        .description = "desc",
        .parameters = &.{
            .{ .name = "matrix", .description = "matrix", .type = .{ .array = &.{ .array = &.integer } }, .required = true },
        },
    };
    const tool = Tool.fromFn(desc, struct {
        pub fn run(alloc: Allocator, matrix: []const []const i64) ![]const u8 {
            return std.fmt.allocPrint(alloc, "{d}", .{matrix.len});
        }
    }.run);

    const args = [_]Argument{
        .{ .name = "matrix", .value = .{ .array = &.{
            .{ .array = &.{ .{ .integer = 1 }, .{ .integer = 2 } } },
            .{ .array = &.{ .{ .integer = 3 }, .{ .integer = 4 } } },
        } } },
    };

    const Helper = struct {
        fn run(test_alloc: Allocator, test_io: Io, t: *const Tool, ss: *SessionState, a: []const Argument) !void {
            var arena = std.heap.ArenaAllocator.init(test_alloc);
            defer arena.deinit();
            _ = try t.execute(test_alloc, arena.allocator(), test_io, ss, "oom-id", a);
        }
    };

    try std.testing.checkAllAllocationFailures(allocator, Helper.run, .{ io, &tool, &session_state, &args });
}

test "execute - null value for optional argument" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = false,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: ?[]const u8) ![]const u8 {
            if (arg1) |val| return allocator.dupe(u8, val);
            return allocator.dupe(u8, "got_null");
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{
        .{ .name = "arg1", .value = .null },
    };
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args);

    try std.testing.expectEqualStrings("got_null", result.result);
}

test "execute - null value for required argument returns ArgumentTypeMismatch" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const desc: llm.types.Tool = .{
        .name = "test_tool",
        .description = "desc",
        .parameters = &.{
            .{
                .name = "arg1",
                .description = "desc",
                .type = .string,
                .required = true,
            },
        },
    };
    const Impl = struct {
        pub fn run(allocator: Allocator, arg1: []const u8) ![]const u8 {
            return allocator.dupe(u8, arg1);
        }
    };
    const tool = Tool.fromFn(desc, Impl.run);
    const args: []const Argument = &.{
        .{ .name = "arg1", .value = .null },
    };
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(testing_allocator, arena.allocator(), io, &session_state, "id", args));
}

test "Tool propagates error.Canceled on execution" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const descriptor: llm.types.Tool = .{
        .name = "test_canceled_tool",
        .description = "tool returning error.Canceled",
        .parameters = &.{},
    };
    const tool_impl = struct {
        pub fn run(_: Allocator) (Allocator.Error || std.Io.Cancelable)![]const u8 {
            return error.Canceled;
        }
    };

    var tool = Tool.fromFn(descriptor, tool_impl.run);
    defer tool.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.Canceled, tool.execute(allocator, arena.allocator(), io, &session_state, "id_cancel", &.{}));
}

test "Tool.fromFn supports any_of parameters with Argument.Value and runtime validation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(allocator, io, .{});
    defer session_state.deinit();

    const ping_props = [_]llm.types.Tool.Param{
        .{ .name = "kind", .description = "", .type = .{ .enumeration = &.{"ping"} }, .required = true },
        .{ .name = "msg", .description = "", .type = .string, .required = false },
    };
    const num_props = [_]llm.types.Tool.Param{
        .{ .name = "kind", .description = "", .type = .{ .enumeration = &.{"num"} }, .required = true },
        .{ .name = "val", .description = "", .type = .integer, .required = true },
    };

    const id_variants = [_]llm.types.Tool.Param.Type{ .string, .integer };
    const act_variants = [_]llm.types.Tool.Param.Type{
        .{ .object = &ping_props },
        .{ .object = &num_props },
    };

    const desc: llm.types.Tool = .{
        .name = "union_tool",
        .description = "Accepts union params",
        .parameters = &.{
            .{ .name = "identifier", .description = "str or int", .type = .{ .any_of = &id_variants }, .required = true },
            .{ .name = "action", .description = "ping or num", .type = .{ .any_of = &act_variants }, .required = false },
        },
    };

    const Impl = struct {
        fn run(alloc: Allocator, identifier: Argument.Value, action: ?Argument.Value) ![]const u8 {
            const id_str = switch (identifier) {
                .string => |s| try std.fmt.allocPrint(alloc, "str:{s}", .{s}),
                .integer => |i| try std.fmt.allocPrint(alloc, "int:{d}", .{i}),
                else => unreachable,
            };
            defer alloc.free(id_str);
            const act_kind: []const u8 = if (action) |a|
                findArgument(a.object, "kind").?.value.string
            else
                "none";
            return std.fmt.allocPrint(alloc, "{s}|{s}", .{ id_str, act_kind });
        }
    };

    const tool = Tool.fromFn(desc, Impl.run);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    // 1. String identifier + ping object
    {
        const ping_args = [_]Argument{.{ .name = "kind", .value = .{ .string = "ping" } }};
        const res = try tool.execute(allocator, arena.allocator(), io, &session_state, "c1", &.{
            .{ .name = "identifier", .value = .{ .string = "abc" } },
            .{ .name = "action", .value = .{ .object = &ping_args } },
        });
        try std.testing.expectEqualStrings("str:abc|ping", res.result);
    }

    // 2. Integer identifier + omitted optional action
    {
        const res = try tool.execute(allocator, arena.allocator(), io, &session_state, "c2", &.{
            .{ .name = "identifier", .value = .{ .integer = 42 } },
        });
        try std.testing.expectEqualStrings("int:42|none", res.result);
    }

    // 3. Mismatched primitive identifier (boolean) -> ArgumentTypeMismatch
    try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(allocator, arena.allocator(), io, &session_state, "c3", &.{
        .{ .name = "identifier", .value = .{ .boolean = true } },
    }));

    // 4. Mismatched discriminated object (missing required `val` on `num`) -> ArgumentTypeMismatch
    {
        const bad_num = [_]Argument{.{ .name = "kind", .value = .{ .string = "num" } }};
        try std.testing.expectError(CallError.ArgumentTypeMismatch, tool.execute(allocator, arena.allocator(), io, &session_state, "c4", &.{
            .{ .name = "identifier", .value = .{ .string = "ok" } },
            .{ .name = "action", .value = .{ .object = &bad_num } },
        }));
    }
}

test "makeExecuteFn rejects invalid any_of descriptors and wrong Zig param types" {
    const ValidFn = struct {
        fn run(_: Allocator, _: Argument.Value) ![]const u8 {
            return "";
        }
    };
    const WrongFn = struct {
        fn run(_: Allocator, _: []const u8) ![]const u8 {
            return "";
        }
    };

    // 1. Empty any_of rejected
    const empty_desc: llm.types.Tool = .{
        .name = "t1",
        .description = "d",
        .parameters = &.{
            .{ .name = "u", .description = "d", .type = .{ .any_of = &.{} }, .required = true },
        },
    };
    try std.testing.expectEqual(ValidationError.UnsupportedType, (comptime makeExecuteFn(empty_desc, ValidFn.run)).err.code);

    // 2. Duplicate property name inside an any_of object branch rejected
    const dup_obj = [_]llm.types.Tool.Param{
        .{ .name = "x", .description = "d", .type = .string, .required = true },
        .{ .name = "x", .description = "d", .type = .integer, .required = true },
    };
    const dup_variants = [_]llm.types.Tool.Param.Type{.{ .object = &dup_obj }};
    const dup_desc: llm.types.Tool = .{
        .name = "t2",
        .description = "d",
        .parameters = &.{
            .{ .name = "u", .description = "d", .type = .{ .any_of = &dup_variants }, .required = true },
        },
    };
    try std.testing.expectEqual(ValidationError.DuplicateParameterName, (comptime makeExecuteFn(dup_desc, ValidFn.run)).err.code);

    // 3. Non-Argument.Value Zig param rejected
    const prim_variants = [_]llm.types.Tool.Param.Type{ .string, .integer };
    const mismatch_desc: llm.types.Tool = .{
        .name = "t3",
        .description = "d",
        .parameters = &.{
            .{ .name = "u", .description = "d", .type = .{ .any_of = &prim_variants }, .required = true },
        },
    };
    try std.testing.expectEqual(ValidationError.ArgumentTypeMismatch, (comptime makeExecuteFn(mismatch_desc, WrongFn.run)).err.code);
}
