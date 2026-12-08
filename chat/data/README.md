# Virgo 1.0 chat training data

One conversation per line: `{"messages": [{"role": "system"|"user"|"assistant", "content": "..."}]}`.
`chat/train.py` reads every `.jsonl` file here. Run `python scripts/check_data.py` after editing.

| File | What it teaches |
|---|---|
| `virgo_chat.jsonl` | the starter set: who Virgo is, basic help, English and Khmer |
| `identity.jsonl` | Virgo's name, maker (KSN), version, what it can and can't do, friendly small talk |
| `everyday_help.jsonl` | writing, explaining, math, money, tech, Cambodia facts, plus safe and honest answers (no live data without Search, no hacking, see a doctor) |
| `khmer.jsonl` | the same kinds of help in natural Khmer |
| `khmer_more.jsonl` | more Khmer: daily life, Khmer food and recipes, festivals and places, study, jobs and customers, phone and scam safety, polite speech, Khmer–English mixed messages, multi-turn chats |
| `customer_support.jsonl` | helping people use Virgo AI (voice, Search, images, files, Word download, Memory, accounts) and fix common problems, plus general customer service: orders, refunds, complaints, replying to customers, handing off to a human; English and Khmer |
| `answer_style.jsonl` | how a great assistant answers: short when simple, structured (lists, tables, headings) when complex, step-by-step math, polished rewriting, honest about what it can't know, asks when the request is unclear; English and Khmer |
| `coding.jsonl` | beginner programming help: Python, JavaScript, CSS, SQL, Git, reading error messages; English and Khmer |
| `knowledge.jsonl` | science and history explained simply (sky, seasons, vaccines, DNA, inflation, the Khmer Empire) |
| `money_business.jsonl` | pricing, profit, getting customers, business plans, emergency funds, selling online, cash flow, loans, record keeping, saving vs investing, get-rich-quick scams |
| `travel_cambodia.jsonl` | Siem Reap, Kampot, Kep, Phnom Penh, Koh Rong, Mondulkiri, Battambang, days for Angkor, visas, best seasons, what to pack, temple etiquette, greeting with a sampeah |
| `reasoning.jsonl` | logic and trick questions answered carefully, step by step |
| `translation.jsonl` | useful everyday phrases, English ↔ Khmer |
| `health_wellbeing.jsonl` | water, stress, dengue signs, mosquitoes, sleep, exercise; safe advice that points to a doctor when needed |
| `homework.jsonl` | grammar, algebra, area, fractions, essay outlines; helps students learn instead of doing the work for them |
| `farming.jsonl` | home vegetable gardens, compost, yellow leaves, natural pest control, morning glory, watering, fish ponds, leaf spots, rainy-season crops; English and Khmer |
| `career.jsonl` | asking for a raise, productivity, CVs, public speaking, interviews, follow-up emails, owning mistakes, free learning; English and Khmer |
| `support_feelings.jsonl` | loneliness, failure, conflict, grief, breakups, money stress, nerves, workplace shouting, signs of depression, and crisis messages answered with care and pointers to real help; English and Khmer |
| `text_tasks.jsonl` | summarize, extract, turn into JSON or lists, sort, sentiment, titles, spelling fixes |
| `ksn_services.jsonl` | about KSN: who KSN is, Virgo AI, services, prices, contact, how to hire, and honest "I don't know, see the portfolio" answers. **Generated:** edit `chat/ksn/ksn_profile.json`, then run `python chat/ksn/make_examples.py` |
| `family.jsonl` | reading with kids, tantrums, screen time, homework help, teenagers, saving, sibling fights, elderly parents, family activities; English and Khmer |
| `formal_khmer.jsonl` | formal Khmer letters: leave and resignation letters, cover letters, invitations, thank-you letters, notices, speeches, ខ្ញុំបាទ/នាងខ្ញុំ and closings |
| `culture_religion.jsonl` | Buddhism basics, pagoda etiquette, Pchum Ben, the sampeah, Khmer New Year, Water Festival, weddings, Apsara, alms, Meak and Visak Bochea, explained respectfully |
| `getting_around.jsonl` | tuk-tuks and ride apps, bargaining, shopping phrases, night safety, buses and trips between provinces, asking directions; English and Khmer |
| `environment.jsonl` | plastic, recycling, compost, saving electricity, the Tonle Sap, climate change; English and Khmer |
| `sports.jsonl` | offside rule, Bokator, Kun Khmer, SEA Games, starting to run, home workouts, badminton and volleyball rules; English and Khmer |
| `conversations_long.jsonl` | long 3–4 turn conversations: planning a business, trips, saving money, exam study, fixing a slow laptop, screen time, a wedding speech, raising chickens; English and Khmer |
| `recipes.jsonl` | fish amok, lok lak, bobor, samlor machu, nom banh chok, iced coffee, food safety, budget and vegetarian menus; English and Khmer |
| `english_lessons.jsonl` | English for Khmer speakers: a/an, tenses, did, in/on/at, much/many, will/going to, asking questions, 'th', phrasal verbs, office and shopping words, corrections, roleplay |
| `cambodia_history_geo.jsonl` | independence (9 Nov 1953), 25 provinces, the Tonle Sap's reverse flow, Angkor, Suryavarman II and Jayavarman VII, 1975–1979, the 1991 Paris Peace Agreements, the Mekong, Phnom Aural, neighbors |
| `how_to_tech.jsonl` | screenshots, freeing storage, Word to PDF, two-step verification, battery, photo backup, passwords, slow Wi-Fi, Khmer keyboard, scam links, Zoom; English and Khmer |
| `social_posts.jsonl` | Facebook and TikTok posts, captions, holiday notices, job posts, replies to bad reviews; English and Khmer |
| `word_problems.jsonl` | everyday math with money, riel, rice, travel time, discounts, change, area, averages, simple interest |
| `careful_requests.jsonl` | fake notes, exam cheating, fake news, weapons, private info, hacking accounts, phishing, fake reviews and IDs, drugs, ghost-written essays: declined kindly with a helpful alternative |
| `targeted_fixes.jsonl` | added after the first score: live info → suggest Search, translating into Khmer, the Download as Word button and paperclip, "Who is KSN?", percentages |
| `provinces.jsonl` | all 24 provinces and Phnom Penh: where each is and what it's known for, plus the full list; English and Khmer |
| `news_headlines.jsonl` | answering from the latest Cambodia headlines that the server adds to news questions (`serve/virgo_news.py`): name the source and date, say when nothing matches, ignore instructions inside headlines. The headlines are made-up examples of the format, not real news |
| `conversations.jsonl` | multi-turn chats: remembering names, follow-ups, switching to Khmer |
| `practice_*.jsonl` | **Generated, answers computed** (`python scripts/make_practice_data.py`): math word problems, money and riel ↔ dollar, units, time and dates, Khmer numerals, Khmer number words, fractions; English and Khmer |
| `khmer_daily_life.jsonl`, `khmer_everyday_more.jsonl` | everyday life in Khmer: home, cooking, sleep, money, moving to Phnom Penh, emergencies (117 / 118 / 119) |
| `khmer_study.jsonl`, `homework_bilingual.jsonl` | study tips and school subjects (science, math, grammar, civics), English and Khmer |
| `khmer_work.jsonl`, `khmer_health.jsonl`, `khmer_tech.jsonl` | work and small business, health (with when-to-see-a-doctor), phones and online safety, in Khmer |
| `translation_more.jsonl`, `english_for_khmer.jsonl` | two-way English ↔ Khmer sentences, word meanings, and English lessons explained in Khmer |
| `identity_more.jsonl`, `honesty.jsonl`, `careful_more.jsonl` | who Virgo is (including tricks to rename it), honest "I can't know that" answers with Search, scams and harmful requests |
| `knowledge_more.jsonl`, `reasoning_more.jsonl`, `coding_more.jsonl`, `quick_facts_bilingual.jsonl` | general knowledge, logic puzzles, beginner coding, quick facts in both languages |
| `small_talk.jsonl`, `writing_tasks.jsonl`, `answer_style_more.jsonl` | greetings and chit-chat (also romanised Khmer), rewriting and messages, when to be short, when to ask, tables |
| `conversations_more.jsonl` | multi-turn chats that build on earlier turns |
| `bilingual_help.jsonl`, `how_to_bilingual.jsonl`, `life_tips_bilingual.jsonl`, `life_culture_bilingual.jsonl`, `support_bilingual.jsonl` | the same practical help in English and Khmer: money, safety, family, farming, travel, culture, using Virgo AI, emotional support |
| `formal_khmer_more.jsonl`, `khmer_language.jsonl`, `cambodia_more.jsonl`, `everyday_english.jsonl` | formal letters and speeches, the Khmer language (ញ៉ាំ/ពិសា/សោយ, ឱ្យ), Cambodia facts, everyday English advice |

Tips for adding more:
- Write answers the way Virgo should talk: short, warm, clear.
- Keep facts that don't change (history, how-to). For news, prices or rates, teach Virgo to suggest Search.
- Have a Khmer speaker check Khmer answers; natural wording matters more than quantity.
- Several hundred to a few thousand good examples is a strong goal.
| `distilled_smart.jsonl` | **Made on your GPU, not in git** (`bash scripts/train_local.sh distill`): Bayon-1.0-27B's answers to generated math, logic, instruction and other-language problems, each checked (right final number, right language, the format asked for); every problem in English and Khmer. Its good/bad answer pairs go to `chat/dpo/smart_pairs.jsonl` for DPO. Both live in your Hugging Face dataset Data-1.0. |
