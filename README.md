# Morning Digest

Every night, GitHub Actions builds the next morning's digest: two tabs. **STEM** is five fresh pieces. **Literary** is up to seven pieces of any age (essays, criticism, fiction, poetry), chosen for the writing rather than the date. It's scheduled several times after midnight Eastern, because GitHub often starts scheduled runs hours late; the first run of the day does the work and the rest exit early. Each run:

1. collects new items from the feeds in `feeds.yaml` (last 48 hours, widening to 7 days on slow days; anything already shown is skipped),
2. splits the sources into the two tabs (by `category`, see the top of `feeds.yaml`) and has Claude (`claude-sonnet-5-5`) pick each tab separately, in two passes: a shortlist from the excerpts, then a final pick after reading the opening 1,500 words of each shortlisted piece. The STEM tab's 5 are 4 picks spread across its fields plus 1 wildcard, judged against `taste.md`, each with a one-line reason to read it. The last few days' picks are shown to the ranker so the fields rotate,
3. saves the day's picks to `state/archive/` and renders the pages (today's digest, Library, Archive), then deploys them to GitHub Pages.

Pieces that need an earlier post to make sense (part 4 of a series, mid-course lecture notes) are flagged and skipped, and no source gets two picks in one day.

### The Literary tab

The Literary tab works differently, because a great essay from 1985 is worth as much as one from this week.

- **Where pieces come from.** Three places: what the magazines published in the last 45 days; their back issues; and curators. Each night the digest opens a few random back issues of The New Yorker (since 1950), the LRB (since 1979), the NYRB (since 1963), Harper's (since 1950), The Paris Review, Granta, n+1, Cabinet, Bookforum and about twenty others (31 archives in all), so over time the whole archive passes in front of the editor. Arts & Letters Daily and Longreads supply pieces from publications that aren't on the list, and the link goes to the original, not the curator.
- **How they're chosen.** Candidates are sampled at random, a few per source, never newest-first. A first pass shortlists 24 from titles, authors and excerpts: 12 recent pieces and 12 from the archives, chosen separately so new writing can't crowd out the old. The editor then reads the opening of each and keeps up to 7, fewer on a thin day. At least 2 of them must be from the archives (three years old or more, or from a back issue); if a selection has fewer, the editor is asked once more. Its brief is `literary.md`, not `taste.md`: no recency preference, a rough balance of essays, criticism, and fiction and poetry, no steering toward engineering, and very little learning from votes (they set the quality bar, not the subjects).
- **Honest introductions.** The editor may only pick a piece whose text it actually read, and writes its introduction from that text alone, to make you want to open it rather than to summarize it. Titles, authors and dates come from the article's own page, never from the model. A piece is never recommended twice.
- **On the page.** An editor's pick, then Essays & Ideas, Criticism, Fiction & Poetry, From the Archives (three years old or more) and Something Unexpected; sections with nothing in them are left out. Each piece shows its form, publication, date or year, author, reading time when it can be measured, and how you can read it: **Free**, **Some free articles** (metered), **Princeton library** (paywalled on the site; The New Yorker is on PressReader through the library) or **Subscription**. The label is per publication, set by `access:` in `feeds.yaml`, so an individual article can differ. Nothing gets around a paywall: for paywalled pieces the editor has read only the free opening, and the link goes to the publisher.
- **Nothing vanishes overnight.** Earlier Literary picks you haven't rated or saved stay under **Still on the shelf** for three weeks (up to 6). Rate one or save it and it leaves at the next build. Everything is also on the Archive page.

Not available: The Browser (subscribers only), The Atlantic's back issues, TLS, Asymptote and Places Journal (they refuse automated requests), and The Hudson Review (rate-limited). New pieces from The Atlantic still come through its feeds.

The page has 👍/👎 buttons on each pick, with reason tags (too verbose, too shallow, great depth…) and an optional note. **Send to GitHub** opens one pre-filled GitHub issue. Submit it and the next run:

- logs the votes to `state/feedback.jsonl` and closes the issue,
- includes your last ~25 reactions (with reasons) in the ranking prompt,
- shows the ranker each source's like/dislike record once it has 3+ votes,
- about once a week, rewrites `state/learned_taste.md`, a short summary of what your votes show, also fed to the ranker.

Each piece also has **Read later** and **Save** buttons. They work instantly in your browser and go out in the same feedback issue, so the next run stores them in `state/library.json` and they appear on any device. Both lists live on a separate **Library** page (`library.html`, linked from the top of the digest), where you can mark read-later items done, keep them, or remove saved ones. Saving a piece also tells the ranker you liked it.

Only issues opened by the repo owner are read, so other people can't change your taste profile.

### One-tap sending (optional)

To skip the trip to GitHub, create a [fine-grained personal access token](https://github.com/settings/personal-access-tokens/new) limited to this one repository with a single permission, **Issues: Read and write**. Then click **Set up one-tap sending** at the bottom of the digest and paste it. The token stays in that browser's local storage (do it once per device) and is sent only to `api.github.com`. After that the button reads **Send** and files the issue itself. If the token expires or fails, the button falls back to the pre-filled form.

## Files

| File | What it is |
|---|---|
| `feeds.yaml` | Feed list (`name`, `url`, optional `category`) |
| `taste.md` | Your taste profile for the STEM tab, written by you. Edit it any time. |
| `literary.md` | The editorial brief for the Literary tab. Edit it any time. |
| `digest.py` | Fetch → rank → render |
| `templates/` | The page: Newsreader + Inter type, light and dark themes, follows your system setting |
| `state/` | Committed by the workflow: `seen.json`, `feedback.jsonl`, `library.json`, `learned_taste.md`, `meta.json`, `pages.json`, and `archive/` (one ~2 KB JSON file per day, shown on the Archive page) |

## Setup

1. **Push this folder to a GitHub repo.** The repo is public by default, so your feedback is too.
2. **Add your API key.** Go to **Settings → Secrets and variables → Actions → New repository secret** and add `ANTHROPIC_API_KEY`. The model is `claude-sonnet-5-5`; set an `ANTHROPIC_MODEL` env var to override it (`claude-haiku-5-5` is cheaper and less careful).
3. **Enable Pages.** Go to **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**.
4. **Allow the workflow to push.** Go to **Settings → Actions → General → Workflow permissions** and choose **Read and write permissions**. This lets it commit `state/`.
5. **Run it once.** Go to **Actions → Daily digest → Run workflow**. The page will be at `https://<you>.github.io/<repo>/`.

Without an API key the digest still builds. Each tab falls back to its newest items, using each one's first sentence as the summary.

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Offline smoke test: synthetic feeds, a fake LLM response, and no state writes.

```bash
python digest.py --mock && open public/index.html
```

Real feeds and a real LLM, without touching `state/` or GitHub issues:

```bash
ANTHROPIC_API_KEY=sk-ant-... python digest.py --dry-run
```

`--no-llm` forces the chronological fallback. To test the feedback button locally, set `DIGEST_REPO=you/repo` so it opens an issue on that repo. Without it, the button copies the JSON to your clipboard.

## Tuning

- **Change what you want:** edit `taste.md` (STEM) or `literary.md` (Literary). They're the top-priority input to each editor.
- **Literary knobs** at the top of `digest.py`: `LITERARY_N` (pieces a day, 7), `LITERARY_WINDOW_DAYS` (what counts as new, 45), `ARCHIVE_YEARS` (3), `SHELF_DAYS` (21).
- **Add or remove sources:** edit `feeds.yaml` (296 entries, 170 of them on the Literary side, grouped by topic). A source's `category` decides its tab; `section: stem` or `section: literary` overrides it. `type: archive` adds a magazine's back catalogue (see the notes at the top of the file). Feeds tagged `wildcard` exist mainly to supply the wildcard slots. Each source contributes at most its 5 newest items per day, so busy feeds can't crowd out quiet blogs.
- **A blog with no RSS feed:** add it with `type: page` and a `link_pattern` regex matching its post URLs (see the Rikiya Takehi entry). The digest watches the index page for new links and reads each new post's title, date and description once.
- **Window:** set the `LOOKBACK_HOURS` env var (default 48).
