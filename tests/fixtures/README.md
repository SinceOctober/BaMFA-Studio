# Case structure fixtures

`aluminium_structure.json` and `wood_structure.json` are structural regression snapshots generated from the D01-D02 audit outputs.

They retain process identifiers and names, process-group membership, active and structural-zero variable topology, aggregate expression membership, ratio numerator/denominator terms, mass-balance expression terms, and source hashes. They intentionally omit the raw numerical observation and prior quantities.

The Aluminium fixture refers to the supplied original Wang repository snapshot. The Wood fixture refers to the supplied ElementTracker repository and `input-global(6).xlsx` snapshot; the exact published Git commit has not been verified. Neither fixture certifies matrix compilation, likelihood equivalence or posterior equivalence. See [third-party notices](../../THIRD_PARTY_NOTICES.md) for public upstream licences and the separate unresolved ElementTracker snapshot permission check.
