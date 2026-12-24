import React from "react";
import { ArrowLeft } from "lucide-react";
import { AppLink } from "../components/AppLink";

export type LegalDoc = "terms" | "privacy" | "refund";

const GITHUB_URL = "https://github.com/Sam-Joshua-S";
const REPO_URL = "https://github.com/Sam-Joshua-S/glassbox";
const X_URL = "https://x.com/SAM_JOSHUA_S";
const LAST_UPDATED = "December 23, 2026";

function Ext({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="text-emerald-300 hover:text-emerald-200 underline underline-offset-2"
    >
      {children}
    </a>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="space-y-2.5">
      <h2 className="text-lg font-semibold text-slate-100">{title}</h2>
      <div className="space-y-2.5 text-sm text-slate-300 leading-relaxed">{children}</div>
    </section>
  );
}

function ContactLine() {
  return (
    <p>
      Contact: open an issue on the{" "}
      <Ext href={REPO_URL + "/issues"}>Glassbox GitHub repository</Ext>, reach the operator on{" "}
      <Ext href={GITHUB_URL}>GitHub (@Sam-Joshua-S)</Ext>, or send a direct message on{" "}
      <Ext href={X_URL}>X (@SAM_JOSHUA_S)</Ext>. You can also use the &ldquo;Share Feedback&rdquo; button at the
      bottom right of any page.
    </p>
  );
}

function Terms({ onNavigate }: { onNavigate: (p: string) => void }) {
  return (
    <>
      <Section title="1. Who operates Glassbox">
        <p>
          Glassbox (https://glassbox-psi.vercel.app) is an educational software product operated by Sam Joshua S,
          an independent developer based in Chennai, Tamil Nadu, India (&ldquo;we&rdquo;, &ldquo;us&rdquo;,
          &ldquo;operator&rdquo;). By using Glassbox you agree to these Terms of Service. If you do not agree, please do
          not use the service.
        </p>
      </Section>
      <Section title="2. The service">
        <p>
          Glassbox provides interactive, in-browser Python labs for learning mechanistic and safety interpretability of
          neural networks, together with visualizers, a field guide, and progress tracking. Python runs locally in your
          browser (Pyodide + NumPy). All 28 current labs are free to play: 15 as a guest and the rest with a free
          account. Optional paid plans (Glassbox Pro, the Founding Member Pass, and Team plans) may be offered later;
          their features are described on the{" "}
          <AppLink href="/pricing" onNavigate={onNavigate} className="text-emerald-300 hover:text-emerald-200 underline underline-offset-2">
            Pricing
          </AppLink>{" "}
          page.
        </p>
      </Section>
      <Section title="3. Educational software license">
        <p>
          We grant you a personal, non-exclusive, non-transferable, revocable license to access and use Glassbox for
          learning, research, teaching, and evaluation purposes. Unless a file states otherwise, the Glassbox source code
          published on GitHub is licensed under the MIT License, and that license governs the source code.
        </p>
        <p>
          Glassbox is provided for education. Lab results, ranks, XP, and any future certificates show practice activity
          only and are not professional qualifications or guarantees of employment or skill.
        </p>
      </Section>
      <Section title="4. Accounts">
        <p>
          An account is optional. If you create one (GitHub OAuth, email magic link, or password), you are responsible for keeping
          access to your email account secure and for activity under your account. You must provide accurate information
          and be legally able to enter into these terms, or have permission from a parent or guardian.
        </p>
      </Section>
      <Section title="5. Acceptable use">
        <p>You agree not to:</p>
        <ul className="list-disc pl-5 space-y-1.5">
          <li>disrupt, overload, or probe the security of the service or its infrastructure;</li>
          <li>use automated means to scrape, spam, or abuse feedback, signup, or telemetry endpoints;</li>
          <li>attempt to access other users&rsquo; accounts or data;</li>
          <li>resell, sublicense, or misrepresent Glassbox content as your own product;</li>
          <li>use Glassbox for any unlawful purpose.</li>
        </ul>
        <p>
          Running your own code inside the in-browser Python sandbox for the labs, including experiments beyond the
          reference solutions, is encouraged.
        </p>
      </Section>
      <Section title="6. Payments">
        <p>
          Paid plans are currently on an early-access waitlist and are not yet billable. When checkout opens, payments
          will be processed by a Merchant of Record that handles secure international card and UPI checkout and issues
          tax/GST-compliant invoices. Prices are shown on the Pricing page, including India purchasing-power pricing
          where available. Refunds are governed by our{" "}
          <AppLink href="/refund" onNavigate={onNavigate} className="text-emerald-300 hover:text-emerald-200 underline underline-offset-2">
            Refund Policy
          </AppLink>
          .
        </p>
      </Section>
      <Section title="7. Intellectual property">
        <p>
          The Glassbox name, design, lab texts, explanations, and visual assets belong to the operator, except for
          third-party names and research referenced for educational purposes, which belong to their respective owners.
          Code you write in the labs remains yours.
        </p>
      </Section>
      <Section title="8. Disclaimer and limitation of liability">
        <p>
          Glassbox is provided &ldquo;as is&rdquo; and &ldquo;as available&rdquo;, without warranties of any kind, to the
          extent permitted by law. The models used in the labs are small deterministic micro-transformers built for
          teaching and do not represent the behavior of production AI systems. To the extent permitted by law, the
          operator is not liable for indirect or consequential damages, or for loss of data or progress, arising from use
          of the service.
        </p>
      </Section>
      <Section title="9. Suspension and termination">
        <p>
          We may suspend or restrict access for accounts that violate these terms. You may stop using Glassbox at any
          time and request deletion of your account data as described in the{" "}
          <AppLink href="/privacy" onNavigate={onNavigate} className="text-emerald-300 hover:text-emerald-200 underline underline-offset-2">
            Privacy Policy
          </AppLink>
          .
        </p>
      </Section>
      <Section title="10. Changes">
        <p>
          We may update these terms as the product evolves. Material changes will be reflected by the &ldquo;Last
          updated&rdquo; date on this page. Continued use after changes means you accept the updated terms.
        </p>
      </Section>
      <Section title="11. Governing law">
        <p>
          These terms are governed by the laws of India. Courts in Chennai, Tamil Nadu, India have exclusive
          jurisdiction, without prejudice to any mandatory consumer-protection rights you have where you live.
        </p>
      </Section>
      <Section title="12. Contact">
        <ContactLine />
      </Section>
    </>
  );
}

function Privacy() {
  return (
    <>
      <Section title="1. Overview">
        <p>
          This Privacy Policy explains what Glassbox, operated by Sam Joshua S (Chennai, India), collects, why, and the
          choices you have. Glassbox is designed to work without an account, and we collect as little as possible.
        </p>
      </Section>
      <Section title="2. What we collect">
        <ul className="list-disc pl-5 space-y-1.5">
          <li>
            <span className="text-slate-100 font-medium">Optional account data:</span> if you sign up, your email address
            and authentication records are stored by our authentication provider, Supabase. If you sign in, your solve
            progress (solved labs, XP, streaks, predictions, preferences) is synced to your account.
          </li>
          <li>
            <span className="text-slate-100 font-medium">Local progress:</span> as a guest, your progress, drafts, and
            settings are stored only in your browser&rsquo;s localStorage.
          </li>
          <li>
            <span className="text-slate-100 font-medium">Waitlist and feedback:</span> if you join a waitlist we store
            the email you enter and the plan you are interested in. If you send feedback, we store your message,
            category, optional rating, the page and lab it relates to, and an email only if you choose to add one.
          </li>
          <li>
            <span className="text-slate-100 font-medium">Anonymous product telemetry:</span> we log basic product events
            (for example page views, lab opens, code runs, accepted solutions, and Python runtime load time) with a
            random session identifier kept in sessionStorage, the page path, lab id, referring site, campaign tags
            (UTM parameters) from the link you arrived through, and whether the visit looks automated (bot detection).
          </li>
        </ul>
      </Section>
      <Section title="3. What we do not collect">
        <ul className="list-disc pl-5 space-y-1.5">
          <li>No third-party advertising trackers and no cross-site tracking cookies.</li>
          <li>We do not sell, rent, or trade your personal data.</li>
          <li>We never see or store payment card details; when checkout opens, the Merchant of Record processes payments.</li>
          <li>The Python code you run executes in your browser and is not uploaded to our servers.</li>
        </ul>
      </Section>
      <Section title="4. How we use data">
        <p>
          We use data to run the service (sign-in, progress sync), to understand which labs are used and where people get
          stuck, to respond to feedback and waitlist requests, and to keep the service secure and free of abuse. We do not
          use your data for advertising.
        </p>
      </Section>
      <Section title="5. Service providers">
        <p>
          We use Supabase for authentication, database storage, and progress sync, and Vercel for hosting and content
          delivery. The in-browser Python runtime is downloaded from the jsDelivr CDN. These providers process data only
          to provide their services. In-browser Python runtime files are loaded from a public CDN, which receives
          standard request information such as your IP address.
        </p>
      </Section>
      <Section title="6. Retention">
        <p>
          Account and progress data is kept while your account exists. Telemetry, waitlist, and feedback records are kept
          only as long as needed to operate and improve Glassbox, and may be aggregated or deleted earlier.
        </p>
      </Section>
      <Section title="7. Your choices and deletion requests">
        <p>
          You can clear guest progress by clearing your browser&rsquo;s site data. To access, correct, or delete your
          account, email address, progress, waitlist entry, or feedback, contact us using the details below. We will
          respond within a reasonable time, and within 30 days at most.
        </p>
      </Section>
      <Section title="8. Children">
        <p>
          Glassbox is intended for learners aged 13 and over. We do not knowingly collect personal data from children
          under 13.
        </p>
      </Section>
      <Section title="9. Changes">
        <p>We may update this policy. The &ldquo;Last updated&rdquo; date above shows the latest revision.</p>
      </Section>
      <Section title="10. Contact">
        <ContactLine />
      </Section>
    </>
  );
}

function Refund() {
  return (
    <>
      <Section title="1. Current status">
        <p>
          Glassbox paid plans (Glassbox Pro, the Founding Member Pass, and Team plans) are currently on an early-access
          waitlist, and no payments are being collected yet. All 28 labs are free to play. This policy applies to every
          purchase once checkout opens.
        </p>
      </Section>
      <Section title="2. 14-day full refund">
        <p>
          If you purchase Glassbox Pro (monthly or annual) or the Founding Member Pass and are not satisfied, you can
          request a <span className="text-slate-100 font-medium">full refund within 14 days of purchase</span>, no
          questions asked. This also applies to India purchasing-power pricing purchases (for example Pro at ₹999/month
          or ₹6,999/year, and the Founding Member Pass at ₹1,999).
        </p>
      </Section>
      <Section title="3. How to request a refund">
        <p>
          Contact us within 14 days of your purchase with the email address used at checkout and your order or receipt
          number. Include &ldquo;Refund request&rdquo; in the subject or message. Approved refunds are issued to the
          original payment method through our Merchant of Record, usually within 5–10 business days depending on your
          bank or UPI provider.
        </p>
        <ContactLine />
      </Section>
      <Section title="4. Subscription cancellation">
        <p>
          You can cancel a Pro or Team subscription at any time through the customer portal link in your receipt email,
          or by contacting us. After cancellation you keep access until the end of the billing period you already paid
          for, and you will not be charged again. Cancelling does not by itself refund the current period, but you can
          still request a refund within 14 days of the most recent charge.
        </p>
      </Section>
      <Section title="5. Renewals">
        <p>
          Subscriptions renew automatically at the end of each billing period unless cancelled. Renewal charges are also
          covered by the 14-day refund window from the date of that charge.
        </p>
      </Section>
      <Section title="6. Team plans">
        <p>
          Team / Hiring plans follow the same 14-day full refund window for the initial purchase. For later billing
          periods or custom agreements, contact us and we will handle requests fairly.
        </p>
      </Section>
      <Section title="7. Changes">
        <p>We may update this policy. The &ldquo;Last updated&rdquo; date above shows the latest revision.</p>
      </Section>
    </>
  );
}

const TITLES: Record<LegalDoc, string> = {
  terms: "Terms of Service",
  privacy: "Privacy Policy",
  refund: "Refund & Cancellation Policy",
};

export function LegalPage({ doc, onNavigate }: { doc: LegalDoc; onNavigate: (path: string) => void }) {
  const links: { doc: LegalDoc; href: string; label: string }[] = [
    { doc: "terms", href: "/terms", label: "Terms of Service" },
    { doc: "privacy", href: "/privacy", label: "Privacy Policy" },
    { doc: "refund", href: "/refund", label: "Refund Policy" },
  ];
  return (
    <div className="py-10 pb-20 max-w-3xl mx-auto space-y-8">
      <div className="space-y-3">
        <AppLink
          href="/"
          onNavigate={onNavigate}
          className="inline-flex items-center gap-1.5 text-xs font-mono text-slate-400 hover:text-slate-200 transition"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Glassbox
        </AppLink>
        <h1 className="text-3xl font-bold text-slate-50">{TITLES[doc]}</h1>
        <p className="text-xs font-mono text-slate-500">
          Last updated: {LAST_UPDATED} · Operator: Sam Joshua S (Glassbox)
        </p>
      </div>

      <div className="rounded-xl border border-slate-800 bg-surface-1 p-5 sm:p-7 space-y-7">
        {doc === "terms" && <Terms onNavigate={onNavigate} />}
        {doc === "privacy" && <Privacy />}
        {doc === "refund" && <Refund />}
      </div>

      <nav className="flex flex-wrap items-center gap-4 text-xs font-mono text-slate-400" aria-label="Legal pages">
        {links
          .filter((l) => l.doc !== doc)
          .map((l) => (
            <AppLink key={l.doc} href={l.href} onNavigate={onNavigate} className="hover:text-slate-200 transition">
              {l.label}
            </AppLink>
          ))}
        <AppLink href="/pricing" onNavigate={onNavigate} className="hover:text-slate-200 transition">
          Pricing
        </AppLink>
      </nav>
    </div>
  );
}
