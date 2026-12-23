/**
 * v2.1 Expert Mode: fade scaffolding by stripping step / hint comments from starter code,
 * leaving imports, function signatures, docstrings, and any real setup code.
 * Pure function — never mutates stored problemDetails.
 */
export function toExpertStarter(starter: string): string {
  const lines = starter.split("\n");
  const out: string[] = [];
  let inDocstring: string | null = null;

  for (const line of lines) {
    const trimmed = line.trim();
    if (inDocstring) {
      out.push(line);
      if (trimmed.includes(inDocstring)) inDocstring = null;
      continue;
    }
    const docMatch = trimmed.match(/^(?:[rRuUbB]{0,2})("""|''')/);
    if (docMatch) {
      const quote = docMatch[1];
      const rest = trimmed.slice(trimmed.indexOf(quote) + 3);
      out.push(line);
      if (!rest.includes(quote)) inDocstring = quote;
      continue;
    }
    // Drop full-line comments (step lists, shape hints, API hints).
    if (trimmed.startsWith("#")) continue;
    out.push(stripTrailingComment(line));
  }

  // Collapse runs of blank lines and trim trailing whitespace.
  const collapsed: string[] = [];
  for (const line of out) {
    if (line.trim() === "" && collapsed.length > 0 && collapsed[collapsed.length - 1].trim() === "") continue;
    collapsed.push(line.replace(/\s+$/, ""));
  }
  return collapsed.join("\n").replace(/\n+$/, "\n");
}

function stripTrailingComment(line: string): string {
  let quote: string | null = null;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quote) {
      if (ch === "\\") i++;
      else if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "#") {
      return line.slice(0, i).replace(/\s+$/, "");
    }
  }
  return line;
}
