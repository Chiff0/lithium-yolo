# Kje je bilo uporabljeno orodje UI (za izjavo mentorju / v nalogi)

Orodje: Claude (Anthropic), prek Claude Code. Spodnji seznam je osnova za razdelek »Uporaba orodij umetne inteligence«
(poglavje 1) in za izjavo, ki jo zahteva fakulteta.

| Področje | Kaj je naredilo UI | Kaj je naredil avtor |
|---|---|---|
| Pogon `lithium` (C++/CUDA) | večino implementacije skozi razvoj; **različico INT8** (kvantizacija, umerjanje) v celoti s pomočjo UI | zasnova, vodenje, preverjanje, odločitve |
| Merilno ogrodje `bench/` | skripte za meritve, statistiko, grafe, lestvico | izvedba meritev na napravi, nadzor |
| Slike (TikZ, matplotlib) | izdelava in prevod v slovenščino | pregled |
| Besedilo poglavij 1–6 | **prvi osnutek** iz zapiskov, meritev in izvorne kode (december 2026) | prvi odstavek uvoda in prva dva odstavka razdelka »Upravljanje pomnilnika« (izvirno); vse ostalo: branje, preverjanje dejstev, predelava |

Kar mora avtor preveriti pred oddajo: vsa mesta, označena z `\preveri{...}` (rdeče, skrijejo se z `\opombefalse`), podatki o strojni
opremi v razdelku 2.3, literatura (`note = {PREVERI ...}` v `literatura.bib`), vse številke proti `bench/results/`.
