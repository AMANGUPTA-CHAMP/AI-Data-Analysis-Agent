"""
agent.py
--------
The core "agent" for the Data Analysis Agent project.

An agent, as opposed to a plain script, follows a loop:
  1. UNDERSTAND — parse what the user is actually asking for
  2. PLAN       — decide which columns/operations are needed
  3. ACT        — generate + execute code (a "tool call") against the data
  4. OBSERVE    — check whether the result actually answers the question
  5. ANSWER     — turn the raw result into a readable response

This module implements that loop twice:
  - A fast, free, rule-based interpreter (`RuleBasedPlanner`) that covers
    common analytical question patterns without needing any API key.
  - An optional LLM-powered planner (`LLMPlanner`) that calls the Anthropic
    API to generate pandas code for questions the rules can't handle —
    used automatically if an ANTHROPIC_API_KEY environment variable is set.

Every call returns a list of "steps" (for the UI to show the agent's
reasoning) plus a final structured result (table / chart / scalar / text).
"""

import os
import re
import difflib
import pandas as pd

from sandbox import run_pandas_code, UnsafeCodeError

NUMERIC_HINT_WORDS = {"sum", "total", "average", "avg", "mean", "count", "min", "max", "revenue", "sales", "units", "price", "cost", "amount", "quantity"}


def _fuzzy_column(word: str, columns: list) -> str | None:
    """Find the closest matching real column name for a word the user typed."""
    word_clean = word.strip().lower().replace(" ", "_")
    lower_map = {c.lower(): c for c in columns}
    if word_clean in lower_map:
        return lower_map[word_clean]
    matches = difflib.get_close_matches(word_clean, list(lower_map.keys()), n=1, cutoff=0.6)
    if matches:
        return lower_map[matches[0]]
    # substring match as a last resort
    for c in columns:
        if word_clean in c.lower() or c.lower() in word_clean:
            return c
    return None


def _find_columns_in_text(text: str, columns: list) -> list:
    found = []
    text_lower = text.lower()
    for c in columns:
        variants = {c.lower(), c.lower().replace("_", " ")}
        if any(v in text_lower for v in variants) and c not in found:
            found.append(c)
    return found


class RuleBasedPlanner:
    """Covers common analytical patterns without needing an LLM."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.columns = list(df.columns)
        self.numeric_cols = list(df.select_dtypes(include="number").columns)
        self.categorical_cols = [c for c in self.columns if c not in self.numeric_cols]

    def plan(self, question: str):
        q = question.lower().strip()
        mentioned = _find_columns_in_text(question, self.columns)

        # --- "how many rows" / "count" ---
        if re.search(r"\bhow many (rows|records|entries)\b", q) or q in {"count", "row count"}:
            return {"kind": "scalar", "label": "Row count", "value": len(self.df)}

        # --- "unique <col>" ---
        m = re.search(r"unique\s+([a-z_ ]+)", q)
        if m:
            col = _fuzzy_column(m.group(1), self.columns)
            if col:
                vals = sorted(self.df[col].dropna().unique().tolist(), key=str)
                return {"kind": "list", "label": f"Unique values in {col}", "value": vals}

        # --- correlation between X and Y ---
        m = re.search(r"correlation between ([a-z_ ]+) and ([a-z_ ]+)", q)
        if m:
            c1 = _fuzzy_column(m.group(1), self.numeric_cols)
            c2 = _fuzzy_column(m.group(2), self.numeric_cols)
            if c1 and c2:
                corr = round(float(self.df[c1].corr(self.df[c2])), 4)
                return {"kind": "scalar", "label": f"Correlation ({c1} vs {c2})", "value": corr}

        # --- top N <group> by <metric> ---
        m = re.search(r"top\s+(\d+)", q)
        top_n = int(m.group(1)) if m else (10 if "top" in q else None)
        if top_n:
            group_col = None
            metric_col = None
            for c in mentioned:
                if c in self.categorical_cols and group_col is None:
                    group_col = c
                elif c in self.numeric_cols and metric_col is None:
                    metric_col = c
            if not group_col and self.categorical_cols:
                group_col = self.categorical_cols[0]
            if not metric_col and self.numeric_cols:
                metric_col = self.numeric_cols[0]
            if group_col and metric_col:
                agg = "sum"
                if any(w in q for w in ["average", "avg", "mean"]):
                    agg = "mean"
                elif "count" in q:
                    agg = "count"
                grouped = self.df.groupby(group_col)[metric_col].agg(agg).sort_values(ascending=False).head(top_n)
                return {
                    "kind": "chart", "label": f"Top {top_n} {group_col} by {agg} of {metric_col}",
                    "group_col": group_col, "metric_col": metric_col,
                    "labels": grouped.index.astype(str).tolist(),
                    "values": [round(float(v), 2) for v in grouped.values],
                    "chart_type": "bar",
                }

        # --- "<metric> by <group>" (e.g. "revenue by region") ---
        if " by " in q and len(mentioned) >= 2:
            group_col = next((c for c in mentioned if c in self.categorical_cols), None)
            metric_col = next((c for c in mentioned if c in self.numeric_cols), None)
            if group_col and metric_col:
                agg = "mean" if any(w in q for w in ["average", "avg", "mean"]) else "sum"
                grouped = self.df.groupby(group_col)[metric_col].agg(agg).sort_values(ascending=False)
                return {
                    "kind": "chart", "label": f"{metric_col} by {group_col} ({agg})",
                    "group_col": group_col, "metric_col": metric_col,
                    "labels": grouped.index.astype(str).tolist(),
                    "values": [round(float(v), 2) for v in grouped.values],
                    "chart_type": "bar",
                }

        # --- sum / total ---
        m = re.search(r"(sum|total) of ([a-z_ ]+)", q) or re.search(r"(sum|total)\s+([a-z_ ]+)", q)
        if m:
            col = _fuzzy_column(m.group(2), self.numeric_cols)
            if col:
                return {"kind": "scalar", "label": f"Total {col}", "value": round(float(self.df[col].sum()), 2)}

        # --- average / mean ---
        m = re.search(r"(average|avg|mean) of ([a-z_ ]+)", q) or re.search(r"(average|avg|mean)\s+([a-z_ ]+)", q)
        if m:
            col = _fuzzy_column(m.group(2), self.numeric_cols)
            if col:
                return {"kind": "scalar", "label": f"Average {col}", "value": round(float(self.df[col].mean()), 2)}

        # --- min / max ---
        m = re.search(r"(minimum|min|lowest)\s+([a-z_ ]+)", q)
        if m:
            col = _fuzzy_column(m.group(2), self.numeric_cols)
            if col:
                return {"kind": "scalar", "label": f"Minimum {col}", "value": round(float(self.df[col].min()), 2)}
        m = re.search(r"(maximum|max|highest)\s+([a-z_ ]+)", q)
        if m:
            col = _fuzzy_column(m.group(2), self.numeric_cols)
            if col:
                return {"kind": "scalar", "label": f"Maximum {col}", "value": round(float(self.df[col].max()), 2)}

        # --- fallback: show a preview table ---
        if any(w in q for w in ["show", "preview", "head", "sample", "data"]):
            preview = self.df.head(10)
            return {"kind": "table", "label": "Data preview (first 10 rows)",
                    "columns": preview.columns.tolist(), "rows": preview.values.tolist()}

        return None  # couldn't confidently answer — caller may fall back to LLM


class LLMPlanner:
    """Uses the Anthropic API to generate pandas code for open-ended questions."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def available(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def plan(self, question: str):
        import anthropic
        client = anthropic.Anthropic()

        schema = "\n".join(f"- {c} ({str(self.df[c].dtype)})" for c in self.df.columns)
        sample = self.df.head(3).to_string(index=False)

        prompt = f"""You are a data analysis agent. A pandas DataFrame called `df` is available with this schema:
{schema}

Sample rows:
{sample}

User question: "{question}"

Write ONLY a short pandas code snippet (no explanation, no markdown fences) that computes the answer
and assigns it to a variable named `result`. `result` should be a pandas Series, DataFrame, or a plain
number/string. Do not import anything — pandas is already available as `pd` and the data as `df`."""

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        code = response.content[0].text.strip()
        code = re.sub(r"^```(python)?|```$", "", code, flags=re.MULTILINE).strip()

        result = run_pandas_code(code, self.df)
        return code, result


def run_agent(df: pd.DataFrame, question: str):
    """
    Runs the full agent loop and returns (steps, result_payload).
    steps: list of {"stage": str, "detail": str, "status": "done"|"skipped"}
    result_payload: dict describing how to render the answer
    """
    steps = []
    steps.append({"stage": "Understand", "detail": f'Parsing question: "{question}"', "status": "done"})

    planner = RuleBasedPlanner(df)
    steps.append({"stage": "Plan", "detail": "Matching question against known analytical patterns (aggregation, top-N, correlation, filters).", "status": "done"})

    outcome = planner.plan(question)

    if outcome is not None:
        steps.append({"stage": "Act", "detail": "Resolved using built-in rule-based interpreter (no LLM call needed).", "status": "done"})
        steps.append({"stage": "Observe", "detail": "Result computed successfully from the dataset.", "status": "done"})
        return steps, {"source": "rules", **outcome}

    llm = LLMPlanner(df)
    if llm.available():
        steps.append({"stage": "Act", "detail": "No rule matched — delegating to LLM to generate pandas code.", "status": "done"})
        try:
            code, result = llm.plan(question)
            steps.append({"stage": "Observe", "detail": f"Generated and safely executed code:\n{code}", "status": "done"})
            payload = _format_llm_result(result)
            return steps, {"source": "llm", **payload}
        except UnsafeCodeError as e:
            steps.append({"stage": "Observe", "detail": f"Generated code failed the safety check: {e}", "status": "error"})
            return steps, {"kind": "error", "label": "Could not safely execute the generated analysis.", "source": "llm"}
        except Exception as e:
            steps.append({"stage": "Observe", "detail": f"Execution error: {e}", "status": "error"})
            return steps, {"kind": "error", "label": "The agent hit an error analyzing this question.", "source": "llm"}
    else:
        steps.append({"stage": "Act", "detail": "No rule matched, and no ANTHROPIC_API_KEY is configured for LLM fallback.", "status": "skipped"})
        return steps, {
            "kind": "error", "source": "none",
            "label": "I couldn't confidently answer that with the built-in rules. Try asking about totals, averages, top-N, correlations, or 'X by Y' breakdowns — or add an ANTHROPIC_API_KEY to enable full LLM-powered analysis for any question.",
        }


def _format_llm_result(result):
    if isinstance(result, pd.DataFrame):
        preview = result.head(20)
        return {"kind": "table", "label": "Result", "columns": preview.columns.tolist(), "rows": preview.values.tolist()}
    if isinstance(result, pd.Series):
        return {"kind": "chart", "label": "Result", "group_col": result.index.name or "category",
                "metric_col": result.name or "value",
                "labels": result.index.astype(str).tolist()[:30],
                "values": [round(float(v), 2) if isinstance(v, (int, float)) else str(v) for v in result.values[:30]],
                "chart_type": "bar"}
    return {"kind": "scalar", "label": "Result", "value": result}
