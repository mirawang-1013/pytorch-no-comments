from __future__ import annotations



import logging

import os

import textwrap

from pathlib import Path

from typing import TYPE_CHECKING



from cli.lib.common.utils import get_wheels

from jinja2 import Template





if TYPE_CHECKING:

    from collections.abc import Iterable, Mapping





logger = logging.getLogger(__name__)



_TPL_CONTENT = Template(

    textwrap.dedent("""\
    ## {{ title }}

    ```{{ lang }}
    {{ content }}
    ```
""")

)



_TPL_LIST_ITEMS = Template(

    textwrap.dedent("""\
    ## {{ title }}
    {% for it in items %}
    - {{ it.pkg }}: {{ it.relpath }}
    {% else %}
    _(no item found)_
    {% endfor %}
    """)

)



_TPL_TABLE = Template(

    textwrap.dedent("""\
    {%- if rows %}
    | {{ cols | join(' | ') }} |
    |{%- for _ in cols %} --- |{%- endfor %}
    {%- for r in rows %}
    | {%- for c in cols %} {{ r.get(c, "") }} |{%- endfor %}
    {%- endfor %}
    {%- else %}
    _(no data)_
    {%- endif %}
""")

)





def gh_summary_path() -> Path | None:

    

    p = os.environ.get("GITHUB_STEP_SUMMARY")

    return Path(p) if p else None





def write_gh_step_summary(md: str, *, append_content: bool = True) -> bool:

    

    sp = gh_summary_path()

    if not sp:

        logger.info("[gh-summary] GITHUB_STEP_SUMMARY not set, skipping write.")

        return False



    md_clean = textwrap.dedent(md).strip() + "\n"



    mode = "a" if append_content else "w"

    with sp.open(mode, encoding="utf-8") as f:

        f.write(md_clean)

    return True





def md_heading(text: str, level: int = 2) -> str:

    

    return f"{'#' * max(1, min(level, 6))} {text}\n"





def md_details(summary: str, content: str) -> str:

    

    return f"<details>\n<summary>{summary}</summary>\n\n{content}\n\n</details>\n"





def summarize_content_from_file(

    output_dir: Path,

    freeze_file: str,

    title: str = "Content from file",

    code_lang: str = "",                        

) -> bool:

    f = Path(output_dir) / freeze_file

    if not f.exists():

        return False

    content = f.read_text(encoding="utf-8").strip()

    md = render_content(content, title=title, lang=code_lang)

    return write_gh_step_summary(md)





def summarize_wheels(path: Path, title: str = "Wheels", max_depth: int = 3):

    items = get_wheels(path, max_depth=max_depth)

    if not items:

        return False

    md = render_list(items, title=title)

    return write_gh_step_summary(md)





def md_kv_table(rows: Iterable[Mapping[str, str | int | float]]) -> str:

    

    rows = list(rows)

    cols = list({k for r in rows for k in r.keys()})

    md = _TPL_TABLE.render(cols=cols, rows=rows).strip() + "\n"

    return md





def render_list(

    items: Iterable[str],

    *,

    title: str = "List",

) -> str:

    tpl = _TPL_LIST_ITEMS

    md = tpl.render(title=title, items=items)

    return md





def render_content(

    content: str,

    *,

    title: str = "Content",

    lang: str = "text",

) -> str:

    tpl = _TPL_CONTENT

    md = tpl.render(title=title, content=content, lang=lang)

    return md

