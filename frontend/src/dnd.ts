// Shared MIME key for dragging a native-IFC-class group (from ClassScopeSelector)
// onto a target label button (ClassButtons) to bulk-classify every element in
// that group at once.
export const IFC_CLASS_DRAG_MIME = "application/x-buvisdataextractor-ifc-class";

// Shared MIME key for dragging the current viewer selection (shift-click,
// box-select, or cross-select) onto a target label button, carrying the
// selected GlobalIds directly as a JSON array (as opposed to
// IFC_CLASS_DRAG_MIME, which carries a class name to look up server-side).
export const SELECTION_DRAG_MIME = "application/x-buvisdataextractor-selection";
