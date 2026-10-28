import type { ClassBudget } from "../types";

interface Props {
  classes: string[];
  budgets: Record<string, ClassBudget>;
  currentModelId: number;
  selectedLabel: string | null;
  onClassify: (label: string) => void;
  disabled?: boolean;
}

function reasonFor(budget: ClassBudget | undefined): string | null {
  if (!budget) return null;
  if (budget.ungated) return null;
  if (budget.target_count <= 0) return "Dataset target not configured";
  if (budget.current_count >= budget.target_count) return `Full (${budget.current_count}/${budget.target_count})`;
  return null;
}

export default function ClassButtons({ classes, budgets, selectedLabel, onClassify, disabled }: Props) {
  return (
    <div className="class-buttons">
      {classes.map((cls) => {
        const budget = budgets[cls];
        const blockedReason = reasonFor(budget);
        const isSelected = selectedLabel === cls;
        return (
          <button
            key={cls}
            className={`class-button${isSelected ? " selected" : ""}${budget?.ungated ? " ungated" : ""}`}
            disabled={Boolean(blockedReason) || disabled}
            title={blockedReason ?? (budget?.ungated ? "Quality flag - not capped by target or model diversity" : undefined)}
            onClick={() => onClassify(cls)}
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
