# Ethics and responsible use

Voice recordings are biometric personal data and voice cloning is dual-use. This project is defensive research.

1. **Consent.** Only record people who have given informed, revocable, written consent that names the uses: speaker
   profiles, cloning for benchmark construction, and (separately) any redistribution. `scripts/make_clones.py` refuses
   rows without `consent=yes`.
2. **No identity-bearing release by default.** Do not publish raw audio or clones of real people without their separate
   consent. Prefer releasing features, protocols and code; release audio only for volunteers who agreed to it.
3. **Data minimisation and security.** Store the minimum, encrypt at rest, keep consent records, honour deletion
   requests (including derived clones and caches). Follow GDPR/local law (voice used to identify a person is special
   category data in the EU).
4. **Fairness.** Report error rates per language pair, accent/dialect and gender; false positives on bilingual or
   accented speakers are a real harm. Treat accent, dialect and emotion as normal variation, never as evidence of forgery.
5. **Evidence, not verdicts.** Output is a likelihood ratio with stated uncertainty and an abstain option. Do not use it
   as the sole basis for legal, employment, financial or immigration decisions.
6. **Dual use.** Do not publish recipes optimised to *evade* the detector. Report failures (including generators that
   defeat the method) openly.
7. **Not for surveillance** of people who have not consented.
