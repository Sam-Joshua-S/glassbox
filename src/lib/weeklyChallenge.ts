import { PROBLEMS, type ProblemIndexEntry } from "../data/problems";

/** Flagship labs rotated as the Weekly Challenge (deterministic by ISO week). */
export const WEEKLY_CHALLENGE_IDS = ["05", "07", "10", "19", "21", "27", "28"] as const;

export function getIsoWeek(date: Date = new Date()): { year: number; week: number } {
  const d = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));
  const day = d.getUTCDay() || 7;
  d.setUTCDate(d.getUTCDate() + 4 - day);
  const yearStart = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
  const week = Math.ceil(((d.getTime() - yearStart.getTime()) / 86400000 + 1) / 7);
  return { year: d.getUTCFullYear(), week };
}

export function getWeeklyChallenge(date: Date = new Date()): {
  problem: ProblemIndexEntry;
  year: number;
  week: number;
  label: string;
} {
  const { year, week } = getIsoWeek(date);
  const absoluteWeek = year * 53 + week;
  const id = WEEKLY_CHALLENGE_IDS[absoluteWeek % WEEKLY_CHALLENGE_IDS.length];
  const problem = PROBLEMS.find((p) => p.id === id) ?? PROBLEMS[0];
  return { problem, year, week, label: `${year}-W${String(week).padStart(2, "0")}` };
}
