---
layout: page
title: Projects
permalink: /projects/
description: Open-source developer tools, paper codebases, books, and research projects.
body_class: page-projects
nav: true
nav_order: 3
display_categories: [tools, papers, work, fun]
horizontal: false
---

{% assign category_labels = "tools:Developer Tools|papers:Papers & Books|work:Grants & Industry|fun:Community & Sharing" | split: "|" %}

<!-- pages/projects.md -->
<div class="projects">
{% if site.enable_project_categories and page.display_categories %}
  <!-- Display categorized projects -->
  {% for category in page.display_categories %}
  {% assign categorized_projects = site.projects | where: "category", category %}
  {% assign sorted_projects = categorized_projects | sort: "importance" %}
  {% assign cat_title = category %}
  {% for pair in category_labels %}
    {% assign kv = pair | split: ":" %}
    {% if kv[0] == category %}
      {% assign cat_title = kv[1] %}
    {% endif %}
  {% endfor %}
  <div class="project-section">
    <a class="project-section-anchor" id="{{ category }}" href=".#{{ category }}">
      <h2 class="category">
        <span>{{ cat_title }}</span>
        <span class="category-count">{{ sorted_projects | size }}</span>
      </h2>
    </a>
    <!-- Generate cards for each project -->
    {% if page.horizontal %}
    <div class="container">
      <div class="row row-cols-1 row-cols-md-2 row-cols-lg-3">
      {% for project in sorted_projects %}
        {% include projects_horizontal.liquid %}
      {% endfor %}
      </div>
    </div>
    {% else %}
    <div class="project-grid">
      {% for project in sorted_projects %}
        {% assign category_code = category | upcase | slice: 0 %}
        {% include projects.liquid serial=forloop.index category_code=category_code %}
      {% endfor %}
    </div>
    {% endif %}
  </div>
  {% endfor %}

{% else %}

<!-- Display projects without categories -->

{% assign sorted_projects = site.projects | sort: "importance" %}

  <!-- Generate cards for each project -->

{% if page.horizontal %}

  <div class="container">
    <div class="row row-cols-1 row-cols-md-2 row-cols-lg-3">
    {% for project in sorted_projects %}
      {% include projects_horizontal.liquid %}
    {% endfor %}
    </div>
  </div>
  {% else %}
  <div class="project-grid">
    {% for project in sorted_projects %}
      {% assign category_code = project.category | default: 'P' | upcase | slice: 0 %}
      {% include projects.liquid serial=forloop.index category_code=category_code %}
    {% endfor %}
  </div>
  {% endif %}
{% endif %}
</div>
