"""The same registry determines the GET routes, nav and page identifiers."""
from stove_guard.web import html
from stove_guard.web.pages import PAGES, PAGE_KEYS
from stove_guard.web.routes import build_router


def test_page_access_and_navigation():
    router = build_router(None)
    assert len(PAGES) == len(PAGE_KEYS)
    assert {key for key, page in PAGES.items() if page.admin} == {"users", "cameras", "settings"}
    for key, page in PAGES.items():
        route, _ = router.match("GET", page.path)
        assert not route.public and route.admin == page.admin
        for role in ("admin", "user"):
            markup = html.page("title", "body", user={"role": role}, active=key)
            visible = not page.admin or role == "admin"
            assert (f'href="{page.path}"' in markup) == visible
            assert f'data-page="{key}"' in markup
            assert markup.count('aria-current="page"') == int(visible)
