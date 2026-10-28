import type { ClassBreakdown } from "../types";

interface Props {
  classes: ClassBreakdown[];
  totalElements: number;
  totalLabeled: number;
  scope: string | null;
  onChange: (scope: string | null) => void;
}

export default function ClassScopeSelector({ classes, totalElements, totalLabeled, scope, onChange }: Props) {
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
          className={`scope-chip${scope === c.ifc_class ? " selected" : ""}`}
          onClick={() => onChange(c.ifc_class)}
        >
          {c.ifc_class} <span className="scope-count">{c.labeled}/{c.total}</span>
        </button>
      ))}
    </div>
  );
}
