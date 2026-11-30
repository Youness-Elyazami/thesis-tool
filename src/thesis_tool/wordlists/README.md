# Word lists for coverage metrics

STAT reads these files for `ngsl_coverage_pct` and `nawl_coverage_pct`:

| File | List (version 1.2, lemmatized for research) | Downloaded as | SHA-256 |
|---|---|---|---|
| `ngsl.csv` | New General Service List: 2,809 word families | [`NGSL_12_lemmatized_for_research.csv`](https://www.newgeneralservicelist.com/s/NGSL_12_lemmatized_for_research.csv) | `d814f2a0a3c61479a2c5ad037661719a0cc6e7dbcde31f181b54f12d0f1e11a4` |
| `ngsl_sup.csv` | NGSL supplementary words: 52 days, months and numbers, counted as NGSL | [`SUP_lemmatized.csv`](https://www.newgeneralservicelist.com/s/SUP_lemmatized.csv) | `7bb4c76cbe43ae87240be4ac7ada370b9e1a0d9d631d8c4430138646965d03f6` |
| `nawl.csv` | New Academic Word List: 959 word families | [`NAWL_12_lemmatized_for_research.csv`](https://www.newgeneralservicelist.com/s/NAWL_12_lemmatized_for_research.csv) | `c28ef95623d79c08a4060d6d6d51d3331115e75a18ee247caa4cc3ae5506b92e` |

All were downloaded on 30 November 2026 and are unchanged apart from the file name.
STAT excludes proper nouns from coverage, so capitalised day and month names that it
reads as proper nouns are not counted either way; the supplement mainly affects numbers.

## Licence and citation

New General Service List and New Academic Word List by Browne, C., Culligan, B., and
Phillips, J., from <https://www.newgeneralservicelist.com>, are licensed under a
[Creative Commons Attribution-ShareAlike 4.0 International
License](https://creativecommons.org/licenses/by-sa/4.0/). Keep this notice with the
files. The site suggests this citation for the NGSL:

> Browne, C., Culligan, B. (2013). The New General Service List. Retrieved from
> https://www.newgeneralservicelist.com.

## Replacing a list

Format: one word family per line, the headword followed by its other forms, separated by
commas, tabs or spaces, in UTF-8 or Windows-1252. Lines starting with `#` are ignored.
Every other word counts as a list member, so remove any title or column-header row.
British and American spellings are treated as the same word. Restart STAT after changing
a file, and update the table above. Without a file, its coverage column is left empty.
