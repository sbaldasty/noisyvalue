Files in formats that `noisyvalue.io` still reads but no longer writes.

`version_12.json` was written by `save` at commit 4085946. `version_9.json` and
`version_10.json` hold the same values, rewritten from it into what those
versions wrote: truncation among the parameters of noise, and for version 9,
sums without tags under `facts`.
