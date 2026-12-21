export const SUPABASE_URL: string =
  import.meta.env.VITE_SUPABASE_URL || "https://jxdxplxflkxappyebsdn.supabase.co";

// Public publishable/anon key only (never service_role). Protected by strict INSERT-only RLS.
export const SUPABASE_ANON_KEY: string =
  import.meta.env.VITE_SUPABASE_ANON_KEY || "sb_publishable_9yTvZRjSqGbTuhzuc_sOBw_QF_7qeQl";
