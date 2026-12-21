export type PlanCheckoutKey = "pro_monthly" | "pro_annual" | "founding" | "team";

export interface CheckoutPlanMeta {
  key: PlanCheckoutKey;
  label: string;
  priceLabel: string;
  envVar: string;
  url: string | null;
}

function readEnvUrl(val: string | undefined): string | null {
  if (!val) return null;
  const trimmed = val.trim();
  return trimmed.length > 0 ? trimmed : null;
}

export const BILLING_PLANS: Record<PlanCheckoutKey, CheckoutPlanMeta> = {
  pro_monthly: {
    key: "pro_monthly",
    label: "Glassbox Pro (Monthly)",
    priceLabel: "$15 / month",
    envVar: "VITE_PRO_MONTHLY_URL",
    url: readEnvUrl(import.meta.env.VITE_PRO_MONTHLY_URL),
  },
  pro_annual: {
    key: "pro_annual",
    label: "Glassbox Pro (Annual)",
    priceLabel: "$99 / year (save 45%)",
    envVar: "VITE_PRO_ANNUAL_URL",
    url: readEnvUrl(import.meta.env.VITE_PRO_ANNUAL_URL),
  },
  founding: {
    key: "founding",
    label: "Founding Member Pass",
    priceLabel: "$49 one-time early access",
    envVar: "VITE_FOUNDING_URL",
    url: readEnvUrl(import.meta.env.VITE_FOUNDING_URL),
  },
  team: {
    key: "team",
    label: "Team / Hiring",
    priceLabel: "$49 / seat / month",
    envVar: "VITE_TEAM_CONTACT_URL",
    url: readEnvUrl(import.meta.env.VITE_TEAM_CONTACT_URL),
  },
};

export function isCheckoutConfigured(key: PlanCheckoutKey): boolean {
  return Boolean(BILLING_PLANS[key].url);
}
