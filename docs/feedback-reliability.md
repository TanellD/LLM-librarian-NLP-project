# Automatic feedback reliability

14 December 2026. Follow-up to the DIVER experiment. The earlier 77 development and 230 transfer outcomes are known. Neither set is a fresh holdout.

Primary test on development: keep the historical majority Direct choice. Require it to be in the current top 100 and to score above both zero and the current leader on the full incoming question with MS MARCO MiniLM-L6-v2. Compare against the original majority policy, unmodified retrieval, and the same two-passage verifier on ranks one and two without memory. Report individual systems, paired question intervals, promoted traffic and official positive share. Unanimity and historical search agreement are exploratory alternatives. No threshold sweep.

Transfer the same comparison to the 230 previously opened title histories. Use the existing highest positive-logit title candidate for initial acceptance since there is no panel on these questions. Compare E5-small-v2 and Diver-Retriever-4B-1020. Preserve the 0.03 matching margin, 100 histories, 50% recurrence, domain weighting and top-100 restriction. MiniLM predictions use only query and passage text. The original question is available only at serving time. No new paid calls.
