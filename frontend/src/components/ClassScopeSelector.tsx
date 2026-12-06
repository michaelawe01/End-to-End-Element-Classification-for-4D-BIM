import { useState } from "react";
import type { ClassBreakdown } from "../types";
import { IFC_CLASS_DRAG_MIME } from "../dnd";

interface Props {
  classes: ClassBreakdown[];
  totalElements: number;
  totalLabeled: number;
  scope: string | null;
  onChange: (scope: string | null) => void;
}

export default function ClassScopeSelector({ classes, totalElements, totalLabeled, scope, onChange }: Props) {
  const [draggingClass, setDraggingClass] = useState<string | null>(null);

  return (
    <div className="scope-selector">
      <button
        className={`scope-chip${scope === null ? " selected" : ""}`}
        onClick={() => onChange(null)}
      >
        All <span className="scope-count">{totalLabeled}/{totalElements}</span>
      </button>
      {classes.map((c) => (
        <button
          key={c.ifc_class}
          draggable
          className={`scope-chip${scope === c.ifc_class ? " selected" : ""}${draggingClass === c.ifc_class ? " dragging" : ""}`}
          onClick={() => onChange(c.ifc_class)}
          onDragStart={(e) => {
            e.dataTransfer.setData(IFC_CLASS_DRAG_MIME, c.ifc_class);
            e.dataTransfer.setData("text/plain", c.ifc_class);
            e.dataTransfer.effectAllowed = "copy";
            setDraggingClass(c.ifc_class);
          }}
          onDragEnd={() => setDraggingClass(null)}
          title={`Drag onto a category below to bulk-classify all ${c.total} ${c.ifc_class} elements`}
        >
          {c.ifc_class} <span className="scope-count">{c.labeled}/{c.total}</span>
        </button>
      ))}
    </div>
  );
}
