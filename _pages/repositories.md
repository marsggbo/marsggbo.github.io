---
layout: page
permalink: /repositories/
title: Repositories
description: Curated open-source frameworks, LLM systems, developer tools, and research codebases.
body_class: page-repositories
nav: true
nav_order: 4
---

{% assign featured_count = site.data.repositories.featured_repos | size %}
{% assign lab_count = site.data.repositories.lab_repos | size %}
{% assign total_curated = featured_count | plus: lab_count %}

<div class="repo-page">
  <div class="repo-showcase">
    <section class="repo-hero">
      <div class="repo-hero-copy">
        <span class="repo-kicker">Open Source Portfolio</span>
        <div class="repo-hero-identity">
          <img
            class="repo-hero-avatar"
            src="{{ site.data.repositories.profile.avatar }}"
            alt="{{ site.data.repositories.profile.username }}"
            loading="eager"
          >
          <div>
            <h2>{{ site.data.repositories.profile.name }}</h2>
            <a class="repo-hero-handle" href="{{ site.data.repositories.profile.url }}" target="_blank" rel="noopener noreferrer">
              <i class="fa-brands fa-github"></i> @{{ site.data.repositories.profile.username }}
            </a>
          </div>
        </div>
        <p class="repo-hero-text">{{ site.data.repositories.profile.bio }}</p>
        <div class="repo-hero-meta">
          <span><i class="fa-solid fa-location-dot"></i> {{ site.data.repositories.profile.location }}</span>
          <span><i class="fa-solid fa-layer-group"></i> LLM Systems · AutoML · DevTools</span>
        </div>
        <div class="repo-hero-actions">
          <a class="repo-cta" href="{{ site.data.repositories.profile.url }}" target="_blank" rel="noopener noreferrer">
            <i class="fa-brands fa-github"></i>
            <span>GitHub Profile</span>
          </a>
          <a class="repo-ghost" href="{{ '/projects/' | relative_url }}">
            <i class="fa-solid fa-diagram-project"></i>
            <span>Project Showcase</span>
          </a>
        </div>
      </div>

      <div class="repo-hero-card">
        <div class="repo-hero-card-label">GitHub Snapshot</div>
        <div class="repo-hero-stats">
          <div class="repo-hero-stat">
            <strong id="repo-stat-stars">{{ site.data.repositories.profile.total_stars }}</strong>
            <span>Total Stars</span>
          </div>
          <div class="repo-hero-stat">
            <strong id="repo-stat-forks">{{ site.data.repositories.profile.total_forks }}</strong>
            <span>Total Forks</span>
          </div>
          <div class="repo-hero-stat">
            <strong id="repo-stat-count">{{ site.data.repositories.profile.public_repos }}</strong>
            <span>Public Repos</span>
          </div>
          <div class="repo-hero-stat">
            <strong id="repo-stat-followers">{{ site.data.repositories.profile.followers }}</strong>
            <span>Followers</span>
          </div>
        </div>
        <a class="repo-hero-all-link" href="{{ site.data.repositories.profile.url }}?tab=repositories" target="_blank" rel="noopener noreferrer">
          <span>Browse all {{ site.data.repositories.profile.public_repos }} repositories on GitHub</span>
          <i class="fa-solid fa-arrow-up-right-from-square"></i>
        </a>
      </div>
    </section>

    <!-- Interactive Filter, Search & Sort Toolbar -->
    <section class="repo-toolbar" aria-label="Filter repositories">
      <div class="repo-filter-tabs" role="tablist">
        <button type="button" class="repo-filter-btn active" data-filter="all">
          All <span class="repo-filter-count">{{ total_curated }}</span>
        </button>
        <button type="button" class="repo-filter-btn" data-filter="tools">Developer Tools</button>
        <button type="button" class="repo-filter-btn" data-filter="llm">LLM &amp; Systems</button>
        <button type="button" class="repo-filter-btn" data-filter="automl">AutoML &amp; Papers</button>
        <button type="button" class="repo-filter-btn" data-filter="notes">Tutorials &amp; Notes</button>
      </div>

      <div class="repo-toolbar-controls">
        <div class="repo-search-wrap">
          <i class="fa-solid fa-magnifying-glass"></i>
          <input
            type="search"
            id="repo-search-input"
            class="repo-search-input"
            placeholder="Search repo, topic, language..."
            aria-label="Search repositories"
          >
        </div>
        <select id="repo-sort-select" class="repo-sort-select" aria-label="Sort repositories">
          <option value="curated">Sort: Curated</option>
          <option value="stars">Sort: Most Stars</option>
          <option value="updated">Sort: Recently Updated</option>
        </select>
      </div>
    </section>

    <section class="repo-shelf" data-shelf="featured">
      <div class="repo-shelf-head">
        <div>
          <span class="repo-kicker">Flagship</span>
          <h3>Flagship &amp; High-Impact <span class="repo-shelf-count" data-shelf-count="featured">{{ featured_count }}</span></h3>
        </div>
        <p>Core open-source frameworks, popular learning repositories, developer tools, and flagship paper codebases.</p>
      </div>

      <div class="repo-curated-grid repo-curated-grid-featured" id="repo-grid-featured">
        {% for repo in site.data.repositories.featured_repos %}
          <article
            class="repo-curated-card"
            data-repo="{{ repo.name | downcase }}"
            data-group="{{ repo.group | default: 'other' }}"
            data-language="{{ repo.language | slugify }}"
            data-stars="{{ repo.stars | default: 0 }}"
            data-updated="{{ repo.updated_at }}"
            data-order="{{ forloop.index }}"
            data-search="{{ repo.name | downcase | escape }} {{ repo.summary | downcase | escape }} {{ repo.language | downcase | escape }} {{ repo.kind | downcase | escape }} {{ repo.topics | join: ' ' | downcase | escape }}"
          >
            <div class="repo-curated-top">
              <span class="repo-kind">{{ repo.kind }}</span>
              <span class="repo-language">
                <span class="repo-lang-dot" data-lang="{{ repo.language | slugify }}"></span>
                {{- repo.language -}}
              </span>
            </div>

            <div class="repo-curated-heading">
              <h4>
                <a href="{{ repo.url }}" target="_blank" rel="noopener noreferrer">
                  <i class="fa-regular fa-bookmark repo-book-icon"></i>
                  <span>{{ repo.name | replace: '_', '_<wbr>' }}</span>
                </a>
              </h4>
            </div>

            <p class="repo-curated-summary">{{ repo.summary }}</p>

            {% if repo.topics %}
              <div class="repo-topic-row">
                {% for topic in repo.topics limit: 4 %}
                  <span class="repo-topic">{{ topic }}</span>
                {% endfor %}
              </div>
            {% endif %}

            <div class="repo-curated-footer">
              <div class="repo-curated-meta">
                <span title="Stars">
                  <i class="fa-solid fa-star repo-star-icon"></i>
                  <b data-repo-stars="{{ repo.name }}">{{ repo.stars }}</b>
                </span>
                <span title="Forks">
                  <i class="fa-solid fa-code-fork"></i>
                  <b data-repo-forks="{{ repo.name }}">{{ repo.forks }}</b>
                </span>
                <span class="repo-updated-date" title="Last updated">{{ repo.updated_at | date: "%b %Y" }}</span>
              </div>

              <div class="repo-curated-actions">
                {% if repo.external_url %}
                  <a class="repo-ghost repo-ghost-small" href="{{ repo.external_url }}" target="_blank" rel="noopener noreferrer">
                    <span>{{ repo.external_label }}</span>
                  </a>
                {% endif %}
                <a class="repo-cta repo-cta-small" href="{{ repo.url }}" target="_blank" rel="noopener noreferrer">
                  <span>Code</span>
                  <i class="fa-solid fa-arrow-up-right-from-square fa-2xs"></i>
                </a>
              </div>
            </div>
          </article>
        {% endfor %}
      </div>
    </section>

    <section class="repo-shelf" data-shelf="lab">
      <div class="repo-shelf-head">
        <div>
          <span class="repo-kicker">Lab &amp; Utilities</span>
          <h3>Research &amp; Creator Utilities <span class="repo-shelf-count" data-shelf-count="lab">{{ lab_count }}</span></h3>
        </div>
        <p>Focused research systems, creator workflow utilities, and standalone engineering tools.</p>
      </div>

      <div class="repo-curated-grid repo-curated-grid-compact" id="repo-grid-lab">
        {% for repo in site.data.repositories.lab_repos %}
          <article
            class="repo-curated-card repo-curated-card-compact"
            data-repo="{{ repo.name | downcase }}"
            data-group="{{ repo.group | default: 'other' }}"
            data-language="{{ repo.language | slugify }}"
            data-stars="{{ repo.stars | default: 0 }}"
            data-updated="{{ repo.updated_at }}"
            data-order="{{ forloop.index }}"
            data-search="{{ repo.name | downcase | escape }} {{ repo.summary | downcase | escape }} {{ repo.language | downcase | escape }} {{ repo.kind | downcase | escape }} {{ repo.topics | join: ' ' | downcase | escape }}"
          >
            <div class="repo-curated-top">
              <span class="repo-kind">{{ repo.kind }}</span>
              <span class="repo-language">
                <span class="repo-lang-dot" data-lang="{{ repo.language | slugify }}"></span>
                {{- repo.language -}}
              </span>
            </div>

            <div class="repo-curated-heading">
              <h4>
                <a href="{{ repo.url }}" target="_blank" rel="noopener noreferrer">
                  <i class="fa-regular fa-bookmark repo-book-icon"></i>
                  <span>{{ repo.name | replace: '_', '_<wbr>' }}</span>
                </a>
              </h4>
            </div>

            <p class="repo-curated-summary">{{ repo.summary }}</p>

            {% if repo.topics %}
              <div class="repo-topic-row">
                {% for topic in repo.topics limit: 4 %}
                  <span class="repo-topic">{{ topic }}</span>
                {% endfor %}
              </div>
            {% endif %}

            <div class="repo-curated-footer">
              <div class="repo-curated-meta">
                <span title="Stars">
                  <i class="fa-solid fa-star repo-star-icon"></i>
                  <b data-repo-stars="{{ repo.name }}">{{ repo.stars }}</b>
                </span>
                <span title="Forks">
                  <i class="fa-solid fa-code-fork"></i>
                  <b data-repo-forks="{{ repo.name }}">{{ repo.forks }}</b>
                </span>
                <span class="repo-updated-date" title="Last updated">{{ repo.updated_at | date: "%Y" }}</span>
              </div>

              <div class="repo-curated-actions">
                {% if repo.external_url %}
                  <a class="repo-ghost repo-ghost-small" href="{{ repo.external_url }}" target="_blank" rel="noopener noreferrer">
                    <span>{{ repo.external_label }}</span>
                  </a>
                {% endif %}
                <a class="repo-cta repo-cta-small" href="{{ repo.url }}" target="_blank" rel="noopener noreferrer">
                  <span>Code</span>
                  <i class="fa-solid fa-arrow-up-right-from-square fa-2xs"></i>
                </a>
              </div>
            </div>
          </article>
        {% endfor %}
      </div>
    </section>

    <div class="repo-empty-state" id="repo-empty-state" hidden>
      <p>No repositories matched your current filter or search query.</p>
      <button type="button" class="repo-ghost repo-ghost-small" id="repo-reset-btn">Reset Filters</button>
    </div>

  </div>
</div>

<script>
  (function () {
    const filterBtns = Array.from(document.querySelectorAll('.repo-filter-btn'));
    const searchInput = document.getElementById('repo-search-input');
    const sortSelect = document.getElementById('repo-sort-select');
    const resetBtn = document.getElementById('repo-reset-btn');
    const emptyState = document.getElementById('repo-empty-state');
    const shelves = [
      { key: 'featured', section: document.querySelector('[data-shelf="featured"]'), grid: document.getElementById('repo-grid-featured') },
      { key: 'lab', section: document.querySelector('[data-shelf="lab"]'), grid: document.getElementById('repo-grid-lab') }
    ];

    let activeFilter = 'all';

    function applyFiltersAndSort() {
      const query = ((searchInput && searchInput.value) || '').trim().toLowerCase();
      const sortBy = (sortSelect && sortSelect.value) || 'curated';
      let totalVisible = 0;

      shelves.forEach(function (shelf) {
        if (!shelf.grid || !shelf.section) return;
        const cards = Array.from(shelf.grid.querySelectorAll('.repo-curated-card'));

        cards.sort(function (a, b) {
          if (sortBy === 'stars') {
            return (Number(b.dataset.stars) || 0) - (Number(a.dataset.stars) || 0);
          }
          if (sortBy === 'updated') {
            return String(b.dataset.updated || '').localeCompare(String(a.dataset.updated || ''));
          }
          return (Number(a.dataset.order) || 0) - (Number(b.dataset.order) || 0);
        });

        let visibleInShelf = 0;
        cards.forEach(function (card) {
          shelf.grid.appendChild(card);
          const groupMatch = activeFilter === 'all' || card.dataset.group === activeFilter;
          const queryMatch = !query || (card.dataset.search || '').indexOf(query) !== -1;
          const show = groupMatch && queryMatch;
          card.hidden = !show;
          if (show) visibleInShelf++;
        });

        shelf.section.hidden = visibleInShelf === 0;
        const badge = document.querySelector('[data-shelf-count="' + shelf.key + '"]');
        if (badge) badge.textContent = String(visibleInShelf);
        totalVisible += visibleInShelf;
      });

      if (emptyState) emptyState.hidden = totalVisible > 0;
    }

    filterBtns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        activeFilter = btn.dataset.filter || 'all';
        filterBtns.forEach(function (b) {
          b.classList.toggle('active', b === btn);
        });
        applyFiltersAndSort();
      });
    });

    if (searchInput) searchInput.addEventListener('input', applyFiltersAndSort);
    if (sortSelect) sortSelect.addEventListener('change', applyFiltersAndSort);
    if (resetBtn) {
      resetBtn.addEventListener('click', function () {
        activeFilter = 'all';
        filterBtns.forEach(function (b) {
          b.classList.toggle('active', b.dataset.filter === 'all');
        });
        if (searchInput) searchInput.value = '';
        if (sortSelect) sortSelect.value = 'curated';
        applyFiltersAndSort();
      });
    }

    // Non-blocking live star/fork sync via GitHub public API (cached in sessionStorage)
    try {
      const cacheKey = 'm2a_gh_repos_v1';
      const applyLiveCounts = function (repos) {
        if (!Array.isArray(repos)) return;
        const map = {};
        let starSum = 0;
        let forkSum = 0;
        repos.forEach(function (r) {
          if (!r || !r.name) return;
          map[r.name.toLowerCase()] = r;
          starSum += Number(r.stargazers_count) || 0;
          forkSum += Number(r.forks_count) || 0;
        });
        document.querySelectorAll('.repo-curated-card').forEach(function (card) {
          const info = map[card.dataset.repo];
          if (!info) return;
          card.dataset.stars = String(info.stargazers_count || 0);
          const starEl = card.querySelector('[data-repo-stars]');
          const forkEl = card.querySelector('[data-repo-forks]');
          if (starEl) starEl.textContent = String(info.stargazers_count || 0);
          if (forkEl) forkEl.textContent = String(info.forks_count || 0);
        });
        if (starSum > 0) {
          const totalStarEl = document.getElementById('repo-stat-stars');
          const totalForkEl = document.getElementById('repo-stat-forks');
          if (totalStarEl) totalStarEl.textContent = String(starSum);
          if (totalForkEl) totalForkEl.textContent = String(forkSum);
        }
      };

      const cached = sessionStorage.getItem(cacheKey);
      if (cached) {
        applyLiveCounts(JSON.parse(cached));
      } else {
        fetch('https://api.github.com/users/marsggbo/repos?per_page=100')
          .then(function (r) { return r.ok ? r.json() : null; })
          .then(function (data) {
            if (Array.isArray(data)) {
              sessionStorage.setItem(cacheKey, JSON.stringify(data));
              applyLiveCounts(data);
            }
          })
          .catch(function () {});
      }
    } catch (_) {}
  })();
</script>
