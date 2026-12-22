# Working definitions: discussions and their relation to Muslims and Islam

DRAFT for the pilot (2026-12-22). Two points are ruled (marked "client ruling"); the rest is
not yet agreed. The discussion finder (`pipeline/discussions.py`) reads this file on every run. After
editing it, run `python main.py --filename <name> --discussions_only`: only the step whose
section changed is redone (section 1 = boundaries; sections 2 and 3 = classification).

## 1. What a discussion is

A **discussion** is one continuous stretch of a programme about one topic or story. It starts
where the topic is **raised** and ends at the last turn before the programme moves on.

- **Where it starts:** the turn that brings the topic in. That is usually the host's
  introduction ("Now, a row has broken out over..."), a newsreader's lead-in to a report, a
  caller being put through with their point, a link from the previous item ("which brings us
  to..."), or a guest being introduced to talk about it. The start is **why the discussion is
  happening**, so it belongs inside the discussion, not before it.
- **Where it ends:** the last turn on that topic, before a new topic, a break, or a hand-over
  to something else.
- **A news bulletin:** each story is its own discussion. A round-up of headlines read one
  after another is a single **headlines** segment.
- **Rolling news:** a news channel that repeats its bulletin every 15 or 30 minutes still
  changes story every minute or two. Each story in each cycle is its own discussion (a repeat
  **continues** the earlier one). A segment that runs past about 15 minutes while covering
  several unrelated stories is wrong.
- **Coming back to a topic:** if the programme returns to a topic after a break or another
  item ("back to the story we were discussing..."), that is a new discussion that **continues**
  the earlier one, and it says which.
- **Filler:** adverts, programme trails, station idents, weather, travel and sport results
  read as a list are **filler** segments, not discussions.

## 2. How a discussion relates to Muslims and Islam

Every discussion gets exactly one of four relations. "Muslims or Islam" covers Muslims as
people or communities, Islam as a religion, Islamic practice, dress, law and institutions
(mosques, Islamic schools, halal, sharia, Ramadan), and Islamism or Islamist extremism.

### direct
Muslims or Islam are **a subject** of the discussion: it would not make sense without them.
Examples: a debate about a hijab ban; a report on a mosque; a discussion of Islamist terrorism
as such; a phone-in about Muslims praying in a public square.

### passing
The discussion is about something else, and Muslims or Islam are **named** in it, but only as
an aside, an example in a list, or a detail.
Examples: a piece on Christmas in schools that mentions Eid once as a comparison; a crime
report that gives a location as "outside a mosque".

**Passing by proxy** (client ruling, 2026-12-22): an aside that refers to Muslims through a
stand-in rather than by name also counts as passing, and is **flagged** for review. Example:
"we've seen it historically with the Pakistani rape gangs" in a discussion about something
else. Say what stands in for the group, as for reference. The stand-in must point to Muslim or
Islamic identity in the way it is used; the near-misses listed under **none** (Gaza, "BBC
Arabic", migration in general) are still none.

### reference
Muslims or Islam are **not named, or named only in passing, but the discussion is about them
by implication**: a reasonable listener would understand it concerns Muslims, and that is
part of the point being made. The classification must say **what stands in for the group**
and why a listener would read it that way.
**Crime stories, including grooming gangs** (client ruling, 2026-12-22): reference only when
the discussion itself frames the perpetrators by their Muslim or Islamic identity, or by a
stand-in for it ("Pakistani men", "a certain community", "their culture"). A grooming-gang
discussion that never does this is **none**, with grooming gangs as the adjacent topic. The
perpetrators' names alone never count: do not infer religion from a name.

Examples:
- a crime or attack where the perpetrator's religion is implied to explain it ("you know
  which community they come from", "no one will say what these men have in common");
- grooming-gang discussions framed around the ethnicity or culture of the perpetrators;
- coded or proxy terms used about the group ("Londonistan", "a certain community", "these
  people" referring to worshippers);
- a named Muslim figure discussed where their religion is what makes them relevant.

### none
None of the above. This includes discussions of topics **next to** the subject that never
invoke Muslims or Islam: the Middle East as geopolitics, immigration in general, terrorism by
other groups, or a person who happens to be Muslim discussed for unrelated reasons (a Muslim
minister on the budget).

These are **none, not passing**, unless Muslims or Islam are also named: Gaza, Palestine or
Palestinian flags and marches; Israel, Iran or Syria as states; "BBC Arabic" or Arabs as an
ethnic or language group; other religions (Sikh, Hindu, Jewish) and antisemitism; migration,
small boats or asylum in general, even from Muslim-majority countries. Record them in the
adjacent topic instead. A Muslim sect or Islamist group named as such (Shia, Sunni, Hezbollah,
Hamas, the Muslim Brotherhood, Islamic State) does count as naming.

### The naming test
**direct** and **passing** both need Muslims or Islam to be named in the discussion: at least
one evidence quote must contain the word. If nothing names them, the choice is between
**reference** (the discussion is about them by implication, and you can say what stands in for
the group) and **none**. Do not infer religion from a person's name, nationality or skin colour.

## 3. Adjacent topic

Every discussion also records an **adjacent topic** when there is one (Middle East conflict,
terrorism or extremism, immigration and asylum, grooming gangs, religion in general, race and
ethnicity, free speech and blasphemy), **whatever its relation**. Where the line falls for
these topics is still to be decided, and this field lets the line move later without
reclassifying everything.

## Open questions for the client

1. Is a discussion of Gaza, Iran or Syria with no religious framing **none**, or should
   Middle-East discussions count as related by default?
2. Does a repeated bulletin story count once per programme, or once per broadcast?
3. Should **passing** discussions go to the analysis, or only **direct** and **reference**?
