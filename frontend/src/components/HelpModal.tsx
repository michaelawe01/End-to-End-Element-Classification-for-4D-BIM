import { useEffect } from "react";

interface Props {
  onClose: () => void;
}

// Single consolidated reference for interaction patterns that used to be
// scattered as inline hints/tooltips across the app (viewer label, footer
// tip, add-class hint, upload hint). Opt-in via the header's "?" button
// instead of always-on text, so the UI itself stays uncluttered.
export default function HelpModal({ onClose }: Props) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="help-modal-overlay" onClick={onClose}>
      <div className="help-modal" onClick={(e) => e.stopPropagation()}>
        <div className="help-modal-header">
          <h3>Guide</h3>
          <button className="review-btn" onClick={onClose} title="Close (Esc)">
            ✕ Close
          </button>
        </div>

        <div className="help-modal-body">
          <section>
            <h4>Model viewer selection</h4>
            <ul>
              <li>Click an element to select it.</li>
              <li>Ctrl/Cmd-click adds an element to a multi-selection.</li>
              <li>Shift-click a selected element to remove it from the selection.</li>
              <li>Right-click-drag to box-select - drag right for window select, drag left for crossing select.</li>
              <li>Right-click a selection for Hide / Isolate / Merge.</li>
            </ul>
          </section>

          <section>
            <h4>Bulk classifying</h4>
            <p>
              Drag a classification chip from the scope bar, or your current viewer selection,
              onto a class button to classify every one of its elements at once.
            </p>
          </section>

          <section>
            <h4>Classes</h4>
            <p>
              A newly added class is available for manual labeling right away, but existing
              trained models won't predict it until they're retrained.
            </p>
          </section>

          <section>
            <h4>Uploads</h4>
            <p>Up to 10 IFC files can be uploaded at once.</p>
          </section>
        </div>
      </div>
    </div>
  );
}
