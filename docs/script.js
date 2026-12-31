/* Footnote numbers toggle their sidenote on narrow screens (on wide screens notes sit in the margin). */
document.addEventListener("click", (e) => {
  const a = e.target.closest('sup a[href^="#sidenote-"]');
  if (!a || innerWidth >= 1200) return;
  e.preventDefault();
  const note = document.getElementById(a.getAttribute("href").slice(1));
  if (!note) return;
  const open = !note.classList.contains("is-open");
  note.classList.toggle("is-open", open);
  a.classList.toggle("is-open", open);
});

function slugify(text) {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
}

function buildToc() {
  const list = document.querySelector(".blog-sidebar ol");
  if (!list) return;
  const headings = [...document.querySelectorAll(".body h2, .body h3")];
  const items = headings.map((heading) => {
    const label = heading.textContent;
    if (!heading.id) heading.id = slugify(label);
    const li = document.createElement("li");
    li.dataset.level = heading.tagName.toLowerCase();
    const a = document.createElement("a");
    a.href = `#${heading.id}`;
    a.textContent = label;
    li.append(a);
    list.append(li);
    return { heading, li };
  });
  const appendix = items.find((item) => item.heading.id === "appendix");
  const appendixSubsections = appendix
    ? items.filter((item) => item.heading.tagName === "H3" && appendix.heading.compareDocumentPosition(item.heading) & Node.DOCUMENT_POSITION_FOLLOWING)
    : [];
  appendixSubsections.forEach((item) => item.li.classList.add("toc-appendix"));
  const update = () => {
    let active = items[0];
    for (const item of items) if (item.heading.getBoundingClientRect().top <= 120) active = item;
    items.forEach((item) => item.li.classList.toggle("is-active", item === active));
    const inAppendix = appendix && appendix.heading.getBoundingClientRect().top <= 120;
    appendixSubsections.forEach((item) => item.li.classList.toggle("is-collapsed", !inAppendix));
  };
  addEventListener("scroll", update, { passive: true });
  update();
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", buildToc);
else buildToc();
