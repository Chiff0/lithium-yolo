# Kje je bilo uporabljeno orodje UI (za izjavo mentorju / v nalogi)

Orodje: Claude (Anthropic), prek Claude Code. Spodnji seznam je osnova za razdelek »Uporaba orodij umetne inteligence«
(poglavje 1) in za izjavo, ki jo zahteva fakulteta.

| Področje | Kaj je naredilo UI | Kaj je naredil avtor |
|---|---|---|
| Pogon `lithium`, koraki 00–13 (do vključno napravnega pomnilnika; CUTLASS je korak 09) | prilagoditev gradnje za aarch64 / JetPack 6 (oktober 2026) | pretežno sam: zasnova, implementacija, odločitve |
| Pogon `lithium`, koraki 14–16 (grafi CUDA, zlivanje v epilogu CUTLASS, konvolucije YOLO na CUTLASS) | pretežni del implementacije | vodenje, preverjanje, odločitve |
| Pogon `lithium`, **različica INT8** (kvantizacija, umerjanje) | v celoti s pomočjo UI | vodenje, preverjanje, odločitve |
| Merilno ogrodje `bench/` | skripte za meritve, statistiko, grafe, lestvico; del izvedbe meritev na napravi (zagon skript) | del izvedbe meritev na napravi, nadzor, oprema |
| Slike (TikZ, matplotlib) | izdelava in prevod v slovenščino | pregled |
| Besedilo poglavij 1–6 | **prvi osnutek** iz zapiskov, meritev in izvorne kode (december 2026), vključno z razdelkom »Sorodna dela« | prvi odstavek uvoda in prva dva odstavka razdelka »Upravljanje pomnilnika« (izvirno); vse ostalo: branje, preverjanje dejstev, predelava |

Kar mora avtor preveriti pred oddajo: vsa mesta, označena z `\preveri{...}` (rdeče, skrijejo se z `\opombefalse`), podatki o strojni
opremi v razdelku 2.3, literatura (`note = {PREVERI ...}` v `literatura.bib`), vse številke proti `bench/results/`.
