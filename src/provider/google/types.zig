const std = @import("std");
const llm = @import("llm");

/// Gemini-specific implementation of the opaque `llm.types.StepContinuation` interface.
pub const StepContinuation = struct {
    interface: llm.types.StepContinuation,
    interaction_id: []const u8,
    allocator: std.mem.Allocator,

    const vtable = llm.types.StepContinuation.VTable{
        .deinit = deinit,
    };

    /// Initializes a new StepContinuation and returns a pointer to the `llm.types.StepContinuation` interface.
    ///
    /// This function creates a copy of the interaction_id and stores it in the new StepContinuation.
    /// The StepContinuation will deallocate the interaction_id when it is deinitialized.
    pub fn init(allocator: std.mem.Allocator, interaction_id: []const u8) !*llm.types.StepContinuation {
        const self = try allocator.create(StepContinuation);
        errdefer allocator.destroy(self);
        const dupe_interaction_id = try allocator.dupe(u8, interaction_id);
        errdefer allocator.free(dupe_interaction_id);
        self.* = .{
            .interface = .{
                .vtable = &vtable,
            },
            .interaction_id = dupe_interaction_id,
            .allocator = allocator,
        };

        return &self.interface;
    }

    /// Frees the resources associated with the StepContinuation.
    pub fn deinit(cont: *llm.types.StepContinuation) void {
        const self: *StepContinuation = @fieldParentPtr("interface", cont);
        const allocator = self.allocator;
        allocator.free(self.interaction_id);
        self.* = undefined;
        allocator.destroy(self);
    }
};
