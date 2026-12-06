import { useState } from "react";
import type { ClassBudget } from "../types";
import { IFC_CLASS_DRAG_MIME, SELECTION_DRAG_MIME } from "../dnd";

interface Props {
  classes: string[];
  budgets: Record<string, ClassBudget>;
  currentModelId: number;
  selectedLabel: string | null;
  onClassify: (label: string) => void;
  onDropIfcClass?: (ifcClass: string, label: string) => void;
  onDropSelection?: (globalIds: string[], label: string) => void;
  disabled?: boolean;
}

function reasonFor(budget: ClassBudget | undefined): string | null {
  if (!budget) return null;
  if (budget.ungated) return null;
  if (budget.target_count <= 0) return "Dataset target not configured";
  if (budget.current_count >= budget.target_count) return `Full (${budget.current_count}/${budget.target_count})`;
  return null;
}

export default function ClassButtons({
  classes, budgets, selectedLabel, onClassify, onDropIfcClass, onDropSelection, disabled,
}: Props) {
  const [dragOverLabel, setDragOverLabel] = useState<string | null>(null);
  const canAcceptDrop = Boolean(onDropIfcClass || onDropSelection);

  return (
    <div className="class-buttons">
      {classes.map((cls) => {
        const budget = budgets[cls];
        const blockedReason = reasonFor(budget);
        const isSelected = selectedLabel === cls;
        const isBlocked = Boolean(blockedReason) || disabled;
        return (
          <button
            key={cls}
            className={`class-button${isSelected ? " selected" : ""}${budget?.ungated ? " ungated" : ""}${
              dragOverLabel === cls ? " drag-over" : ""
            }`}
            disabled={isBlocked}
            title={blockedReason ?? (budget?.ungated ? "Quality flag - not capped by target or model diversity" : undefined)}
            onClick={() => onClassify(cls)}
            onDragOver={(e) => {
              if (isBlocked || !canAcceptDrop) return;
              e.preventDefault();
              e.dataTransfer.dropEffect = "copy";
            }}
            onDragEnter={(e) => {
              if (isBlocked || !canAcceptDrop) return;
              e.preventDefault();
              setDragOverLabel(cls);
            }}
            onDragLeave={() => setDragOverLabel((d) => (d === cls ? null : d))}
            onDrop={(e) => {
              setDragOverLabel(null);
              if (isBlocked) return;
              e.preventDefault();
              // Two distinct drag payloads can land here: a whole native-IFC-
              // class group (from the scope selector) or the current viewer
              // multi-selection - checked in this order since a selection
              // drag never also carries the class-group MIME.
              const selectionJson = e.dataTransfer.getData(SELECTION_DRAG_MIME);
              if (selectionJson && onDropSelection) {
                try {
                  const ids = JSON.parse(selectionJson) as string[];
                  onDropSelection(ids, cls);
                } catch {
                  /* malformed payload - ignore */
                }
                return;
              }
              const ifcClass = e.dataTransfer.getData(IFC_CLASS_DRAG_MIME);
              if (ifcClass && onDropIfcClass) onDropIfcClass(ifcClass, cls);
            }}
          >
            <span className="class-name">{cls}</span>
            <span className="class-progress">
              {budget ? (budget.ungated ? `${budget.current_count}` : `${budget.current_count}/${budget.target_count || "?"}`) : "—"}
            </span>
          </button>
        );
      })}
    </div>
  );
}
