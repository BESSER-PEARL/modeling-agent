"""
GUI No-Code Diagram Handler
Handles generation of GUINoCodeDiagram models for GrapesJS-based editor.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from datetime import datetime
from decimal import Decimal
from html import escape as _html_escape
from typing import Any

from llm.model_config import (
    MODEL_GENERATION_GUI,
    MODEL_GENERATION_SMALL,
    MODEL_REASONING,
)
from prompts import gui as gui_prompts
from protocol.actions import Action, model_reply
from schemas import (
    AuthoredSystemGUISpec,
    GUIModificationBatchSpec,
)
from utilities.class_metadata import format_class_metadata_for_prompt

from ..core.base_handler import BaseDiagramHandler, ModelRefusal, ReplyNow
from .gui_blocks import (
    _FILTER_NUMBER_RE,
    _FILTER_OPERATORS,
    _FILTER_SYNTAX_RE,
    _FILTER_TRUTH,
    _ISO_DATE_START_RE,
    _UNUSABLE_FILTER_MESSAGE,
    _action_button_component,
    _bind_filter,
    _card_wrap,
    _filter_expression,
    _filter_value,
    _footer_component,
    _has_unusable_filter,
    _method_buttons_row,
    _metric_binding,
    _metric_card_component,
    _nav_header_component,
    _stat_placeholder,
    _stats_grid_component,
)
from .gui_design_system import (
    _hex_to_rgba,
    block_exemplars,
    merge_theme_overrides,
    pick_domain,
    stylesheet_rules_from_tokens,
    theme_tokens,
)
from .gui_forms_charts import (
    _INPUT_TYPES,
    _all_attributes,
    _build_series,
    _chart_component,
    _coerce_table_rows,
    _convert_table_rows_to_chart_data,
    _create_form_attributes,
    _dashboard_component,
    _display_attribute,
    _dummy_chart_data,
    _dummy_pie_data,
    _extract_sample_data,
    _find_attribute,
    _form_component,
    _has_read_only_table,
    _html_data_table_node,
    _is_id_like,
    _is_required,
    _is_server_owned,
    _labelled_input,
    _make_enum_select,
    _name_forms,
    _names_match,
    _pick_data_field,
    _pick_label_field,
    _resolve_class_binding,
    _table_columns,
    _table_component,
    _value_attribute,
)
from .gui_html_converter import (
    components_to_html,
    html_to_components,
    lift_actions_from_text,
    lift_controls_from_labels,
    splice_widget,
)
from .gui_page_actions import (
    _CRUD_FILLER,
    _CRUD_RELATION_WORDS,
    _CRUD_VERBS,
    _FORM_CONTROL_TAGS,
    _NON_FIELD_INPUT_TYPES,
    _add_new_pages_to_navs,
    _band_copy,
    _bind_form,
    _build_page_index,
    _class_host_pages,
    _contains_phrase,
    _control_attribute,
    _crud_intent,
    _drop_id_rules,
    _drop_nav_entries,
    _find_method,
    _find_page,
    _form_controls,
    _fresh_ids,
    _id_of_rule,
    _is_link,
    _list_pages,
    _make_crud_button,
    _make_method_button,
    _make_navigate_button,
    _method_from_label,
    _model_ids,
    _nav_entries,
    _page_from_label,
    _page_list_entries,
    _place_band,
    _point_link,
    _reid,
    _retarget_links,
    _route_table,
    _rule_for_id,
    _shell_holding,
    _single_link,
    _swap_look,
    _wire_model_actions,
    _wire_page_actions,
    _without_ids,
    _words,
)
from .gui_salvage import (
    _collect_data_uri_assets,
)
from .gui_sections import (
    _BIND_CHART_KINDS,
    _HEADING_TAGS,
    _bind_default_title,
    _build_bind_widget,
    _build_bound_section,
    _build_section_component,
    _ds_card_section,
    _ensure_section_class,
    _first_heading_text,
    _is_chrome_section,
    _keep_element,
    _kpi_rows,
    _legacy_section_component,
    _normalize_html_section,
    _prepend_heading,
    _remove_heading,
    _two_column_component,
    _widget_fallback_title,
)
from .gui_widgets_base import (
    _AGGREGATIONS,
    _CHART_COLORS,
    _CSS_BLOCK_RE,
    _CSS_TOP_LEVEL_RE,
    _FULL_WIDTH_CLASSES,
    _MAX_LLM_CSS_RULES,
    _NAMED_COLORS,
    _PIE_COLORS,
    _SAFE_SELECTOR_RE,
    _SECTION_SOURCE_BUDGET,
    _STORED_ROUTE_RE,
    DEFAULT_GUI_VERSION,
    GUI_COMPLETE_SYSTEM_MAX_TOKENS,
    _aggregation,
    _band_kind,
    _classes_of,
    _clean_text,
    _coerce_numeric,
    _content_component,
    _default_gui_model,
    _default_wrapper_component,
    _ensure_page_wrapper,
    _feature_list_component,
    _fit_nested_grids,
    _grid_column_count,
    _heading_text,
    _hero_component,
    _human_label,
    _is_footer,
    _is_full_width,
    _is_main,
    _iter_section_components,
    _main_container,
    _match_section,
    _model_page_routes,
    _navs,
    _new_page_wrapper,
    _node_text,
    _normalize_gui_model,
    _page_band,
    _page_route,
    _page_routes,
    _page_shell,
    _parse_llm_css,
    _resolve_color,
    _sanitize_page_name,
    _section_has_heading,
    _section_label,
    _section_type,
    _set_section_heading,
    _slug,
    _walk_nodes,
)

logger = logging.getLogger(__name__)


class GUINoCodeDiagramHandler(BaseDiagramHandler):
    """Handler for GUI no-code diagram generation."""

    _SYSTEM_FAILURE_MESSAGE = "I couldn't generate that GUI. Please try again or rephrase your request."

    def get_diagram_type(self) -> str:
        return "GUINoCodeDiagram"

    def get_system_prompt(self, class_info: str = "") -> str:
        class_block = f"\n\n{class_info}" if class_info else ""
        return gui_prompts.system_prompt(class_block)

    def _parse_page_spec(
        self,
        spec: dict[str, Any],
        class_metadata: list[dict[str, Any]] | None = None,
        all_page_names: list[str] | None = None,
        project_name: str = "BESSER",
        tokens: dict[str, Any] | None = None,
        page_index: list[dict[str, str]] | None = None,
        page_entry: dict[str, str] | None = None,
        class_pages: dict[str, dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        page_name = (page_entry or {}).get("name") or _sanitize_page_name(spec.get("name"), fallback="Page")
        page_index = page_index or _build_page_index(all_page_names or [page_name])
        page_entry = (
            page_entry
            or next((p for p in page_index if p["name"] == page_name), None)
            or _build_page_index([page_name])[0]
        )
        raw_sections = spec.get("sections") if isinstance(spec.get("sections"), list) else []
        sections = [item for item in raw_sections if isinstance(item, dict)]

        wrapper = _default_wrapper_component(tokens)

        # Inject a navigation header bar at the top of every page
        page_components: list[dict[str, Any]] = []
        if all_page_names and len(all_page_names) > 1:
            page_components.append(
                _nav_header_component(
                    page_names=all_page_names,
                    active_page=page_name,
                    project_name=project_name,
                    tokens=tokens,
                )
            )

        page_components.extend(
            _kpi_rows([(section, _build_section_component(section, class_metadata)) for section in sections])
        )
        _wire_page_actions(page_components, page_entry, page_index, class_pages or {}, class_metadata)

        # Separate full-width components (hero, footer, nav) from card sections.
        # Card sections are wrapped in a <main> container with max-width for
        # a clean centered layout. Covers both the legacy ``assistant-*`` skin
        # and the ``ds-*`` design-system classes; the class attribute
        # may carry several classes, so match on any token.
        final_components: list[dict[str, Any]] = []
        main_children: list[dict[str, Any]] = []
        for comp in page_components:
            if _is_full_width(comp):
                # Flush accumulated main children first
                if main_children:
                    final_components.append(_main_container(main_children))
                    main_children = []
                final_components.append(comp)
            else:
                main_children.append(comp)

        if main_children:
            final_components.append(_main_container(main_children))

        wrapper["components"] = final_components

        return {
            "id": page_entry["id"],
            "name": page_name,
            "route_path": page_entry["route"],
            "frames": [{"component": wrapper}],
        }

    def _append_section(
        self, model: dict[str, Any], page_name: str, section_component: dict[str, Any]
    ) -> dict[str, Any]:
        pages = model.get("pages") if isinstance(model.get("pages"), list) else []
        if not pages:
            pages = _default_gui_model()["pages"]
            model["pages"] = pages

        target_page = None
        normalized_target = page_name.lower().strip()
        for page in pages:
            if not isinstance(page, dict):
                continue
            if _clean_text(page.get("name")).lower() == normalized_target:
                target_page = page
                break

        if target_page is None:
            target_page = {
                "name": _sanitize_page_name(page_name, fallback="Page"),
                "route_path": f"/{re.sub(r'[^a-z0-9-]+', '-', page_name.lower()).strip('-') or 'page'}",
                "frames": [{"component": _new_page_wrapper(model)}],
            }
            pages.append(target_page)

        wrapper = _ensure_page_wrapper(target_page)
        components = wrapper["components"]
        # A second nav (breadcrumbs, tabs) does not go above the page's menu.
        if _band_kind(section_component) == "nav" and _page_band(wrapper, "nav") is None:
            components.insert(0, section_component)
            return model
        shell = _page_shell(_ensure_page_wrapper(target_page))
        mains = [c for c in (shell["components"] if shell else components) if _is_main(c)]
        if mains and (shell or not _is_full_width(section_component)):
            mains[-1].setdefault("components", []).append(section_component)
            return model
        if not _is_full_width(section_component):
            section_component = _main_container([section_component])
        # Before a trailing footer, not below it.
        at = len(components) - 1 if components and _is_footer(components[-1]) else len(components)
        components.insert(at, section_component)
        return model

    # ------------------------------------------------------------------
    # Message Builders
    # ------------------------------------------------------------------

    def _build_gui_system_message(self, pages: list, left_out: list[str] | None = None) -> str:
        """Build a descriptive message for a complete GUI model.

        *left_out* names the metric cards that were not built.
        """
        page_names = [p.get("name", "Page") for p in pages[:5] if isinstance(p, dict)]
        msg = f"I built **{len(pages)}** screen(s) for your app"
        if page_names:
            msg += f": {', '.join(f'**{n}**' for n in page_names)}"
            if len(pages) > 5:
                msg += f" (+{len(pages) - 5} more)"
        msg += "."
        if left_out:
            cards = ", ".join(f"**{title}**" for title in left_out)
            msg += (
                f" I left out the metric card{'s' if len(left_out) > 1 else ''} {cards}: "
                "the condition cannot be computed from the class diagram."
            )
        msg += " Want me to add more screens or change the layout?"
        return msg

    def _structured_max_tokens(self, response_schema) -> int:
        # Multi-page authored GUIs (and batches carrying authored HTML) need
        # the same extended budget the free-text path used — the shared LARGE
        # tier truncates real multi-page apps.
        if response_schema.__name__ in ("AuthoredSystemGUISpec", "GUIModificationBatchSpec"):
            return GUI_COMPLETE_SYSTEM_MAX_TOKENS
        return super()._structured_max_tokens(response_schema)

    def _prepare_system(
        self, user_request: str, existing_model: dict[str, Any] | None = None, **kwargs
    ) -> tuple[str, str]:
        """``(domain, system_prompt)``."""
        class_metadata: list[dict[str, Any]] | None = kwargs.get("class_metadata")
        class_block = ""
        if class_metadata:
            class_block = (
                "\n\n" + format_class_metadata_for_prompt(class_metadata) + "\n\n" + gui_prompts.STATIC_COPY_RULES
            )
        # Screenshots / mockups to reproduce, as data URLs (#643).
        images = kwargs.get("images") or ()
        mockup_block = f"\n\n{gui_prompts.mockup_block(len(images))}" if images else ""

        # Pick the design domain up front (deterministic keyword heuristic). It
        # drives BOTH the exemplars injected into the authoring prompt below and
        # the final stylesheet at assembly; the LLM may override it via a
        # top-level "domain" field in its output.
        domain = pick_domain(user_request)
        exemplars = block_exemplars(domain)
        exemplars_block = "\n\n".join(f"<!-- {name} -->\n{markup}" for name, markup in exemplars.items())

        interactions_block = gui_prompts.interactions_block(bool(class_metadata))

        return domain, gui_prompts.complete_system_prompt(
            domain,
            exemplars_block,
            interactions_block,
            class_block,
            mockup_block,
        )

    def _build_system(
        self,
        user_request: str,
        existing_model: dict[str, Any] | None = None,
        *,
        prepared=None,
        **kwargs,
    ) -> dict[str, Any]:
        class_metadata: list[dict[str, Any]] | None = kwargs.get("class_metadata")
        images = kwargs.get("images") or ()
        domain, system_prompt = prepared

        # --- Two-pass generation for richer UI design ---
        if class_metadata:
            data_model_step = gui_prompts.data_model_step_for_classes(format_class_metadata_for_prompt(class_metadata))
            chart_rule = gui_prompts.CHART_RULE_FOR_CLASSES
        else:
            data_model_step = gui_prompts.DATA_MODEL_STEP
            chart_rule = gui_prompts.CHART_RULE
        # With class metadata, the reasoning pass reads the class model from
        # data_model_step, not from the workspace block's summaries.
        reasoning_request = kwargs.get("reasoning_request") if class_metadata else None
        reasoning_prompt = gui_prompts.reasoning_prompt(
            reasoning_request or user_request,
            data_model_step,
            chart_rule,
            domain,
        )
        if images:
            reasoning_prompt += gui_prompts.MOCKUP_REASONING_ADDENDUM

        # Complete-system generation → LARGE tier; reasoning pass on
        # the REASONING tier (see model_config).
        parsed = self.predict_two_pass_structured(
            user_request=user_request,
            system_prompt=system_prompt,
            reasoning_prompt=reasoning_prompt,
            response_schema=AuthoredSystemGUISpec,
            model=MODEL_GENERATION_GUI,
            reasoning_model=MODEL_REASONING,
            images=images,
        )
        spec = parsed.model_dump()
        # Drop any section carrying neither authored html nor a binding, and
        # a metric whose filter the class model cannot evaluate.
        left_out: list[str] = []
        for page in spec.get("pages", []):
            sections = [
                sc
                for sc in page.get("sections", [])
                if isinstance(sc, dict)
                and (
                    _clean_text(sc.get("html"))
                    or (isinstance(sc.get("bind"), dict) and _clean_text((sc.get("bind") or {}).get("kind")))
                )
            ]
            page["sections"] = [sc for sc in sections if not _has_unusable_filter(sc.get("bind"), class_metadata)]
            dropped = [sc for sc in sections if sc not in page["sections"]]
            if dropped:
                left_out += [_clean_text(sc["bind"].get("title"), fallback="untitled") for sc in dropped]
                logger.warning(
                    "[GUINoCode] %d metric card(s) left out of page %r: filter not on the class diagram",
                    len(dropped),
                    page.get("name"),
                )

        pages_spec = spec.get("pages") if isinstance(spec.get("pages"), list) else []
        project_name = spec.get("projectName", "App")
        pages_spec = [p for p in pages_spec if isinstance(p, dict)]
        all_page_names = [_sanitize_page_name(p.get("name"), fallback=f"Page{i}") for i, p in enumerate(pages_spec, 1)]
        page_index = _build_page_index(all_page_names)
        class_pages = _class_host_pages(pages_spec, page_index, class_metadata)

        # Resolve the theme FIRST — the nav header and page wrapper are
        # assembled from these tokens, so the whole page (not just the
        # ds-* sections) wears the app's actual identity.
        spec_domain = _clean_text(spec.get("domain")) or domain
        theme_overrides = spec.get("theme") if isinstance(spec.get("theme"), dict) else None
        try:
            if theme_overrides and any(theme_overrides.values()):
                tokens = merge_theme_overrides(spec_domain, theme_overrides)
            else:
                tokens = theme_tokens(spec_domain)
            styles = stylesheet_rules_from_tokens(tokens)
        except Exception:
            logger.warning(
                "[GUINoCode] stylesheet_rules failed; falling back to empty styles",
                exc_info=True,
            )
            tokens = None
            styles = []

        # The LLM's own stylesheet (custom app-* classes) layers on top of
        # the design-system baseline — its creative freedom beyond the kit.
        try:
            llm_rules = _parse_llm_css(spec.get("css"))
            if llm_rules:
                styles = styles + llm_rules
                logger.info("[GUINoCode] LLM stylesheet accepted (%d rules)", len(llm_rules))
        except Exception:
            logger.warning("[GUINoCode] LLM stylesheet parse failed", exc_info=True)

        pages = [
            self._parse_page_spec(
                page,
                class_metadata,
                all_page_names=all_page_names,
                project_name=project_name,
                tokens=tokens,
                page_index=page_index,
                page_entry=entry,
                class_pages=class_pages,
            )
            for page, entry in zip(pages_spec, page_index)
        ]
        if not pages:
            return self._error_response(
                "I couldn't produce any pages for that request — your "
                "current screens are untouched. Try describing the app "
                "again with a bit more detail."
            )
        fitted = _fit_nested_grids(pages, styles)
        if fitted:
            logger.info("[GUINoCode] %d nested grid(s) fitted to their children", fitted)

        model = {
            "pages": pages,
            "styles": styles,
            "assets": _collect_data_uri_assets(pages),
            "symbols": [],
            "version": DEFAULT_GUI_VERSION,
        }

        return model_reply(
            Action.INJECT_COMPLETE_SYSTEM,
            self.get_diagram_type(),
            model,
            self._build_gui_system_message(pages, left_out),
        )

    def _system_failure_reply(self, exc, user_request, existing_model, **kwargs) -> dict[str, Any]:
        if kwargs.get("images"):
            return self._error_response(
                "I couldn't build a GUI from that image. Reading images needs a "
                "model with vision (OpenAI or Anthropic); with your own key, check "
                "that its model accepts images. Please try again, or describe the "
                "page instead."
            )
        return super()._system_failure_reply(exc, user_request, existing_model, **kwargs)

    def _system_crash_reply(self, exc, user_request, existing_model, **kwargs) -> dict[str, Any]:
        return self._error_response(
            "Something went wrong while assembling that GUI — your current screens are untouched. Please try again."
        )

    def _prepare_modification(self, user_request: str, current_model: dict[str, Any] | None = None, **kwargs) -> Any:
        """``(model, page_names, user_prompt, system_prompt)``.

        ``model`` is edited in place, so every reply after the LLM call
        carries the model as far as the edit got.
        """
        class_metadata: list[dict[str, Any]] | None = kwargs.get("class_metadata")
        class_block = ""
        if class_metadata:
            class_block = (
                "\n\n" + format_class_metadata_for_prompt(class_metadata) + "\n\n" + gui_prompts.STATIC_COPY_RULES
            )

        model = _normalize_gui_model(current_model)
        page_names = [
            _clean_text(page.get("name"))
            for page in model.get("pages", [])
            if isinstance(page, dict) and _clean_text(page.get("name"))
        ]

        raw_request = _clean_text(kwargs.get("raw_request")) or user_request
        user_prompt = gui_prompts.modification_request(
            kwargs.get("conversation_context") or "",
            self._page_outline(model),
            self._section_sources(model, class_metadata),
            raw_request,
        )
        prompt = gui_prompts.modification_prompt(class_metadata, class_block)
        return model, page_names, user_prompt, prompt

    def _build_modification(
        self,
        user_request: str,
        current_model: dict[str, Any] | None = None,
        *,
        prepared=None,
        **kwargs,
    ) -> dict[str, Any]:
        class_metadata: list[dict[str, Any]] | None = kwargs.get("class_metadata")
        model, _, user_prompt, prompt = prepared
        # Modification → SMALL generation tier (latency-sensitive); the
        # batch schema rides the LARGE token budget for authored HTML.
        parsed = self.predict_structured(
            user_prompt,
            GUIModificationBatchSpec,
            system_prompt=prompt,
            model=MODEL_GENERATION_SMALL,
        )
        operations = parsed.model_dump().get("operations") or []
        messages: list[str] = []
        for op in operations[:5]:
            if not isinstance(op, dict):
                continue
            # Recompute page names between ops — an earlier add/rename
            # must be visible to the next op in the same batch.
            page_names = [
                _clean_text(page.get("name"))
                for page in model.get("pages", [])
                if isinstance(page, dict) and _clean_text(page.get("name"))
            ]
            model, message = self._apply_modification_spec(
                model,
                op,
                page_names,
                class_metadata,
            )
            messages.append(message)
        if not messages:
            raise ValueError("empty modification batch")
        combined = messages[0] if len(messages) == 1 else "\n".join(f"- {m}" for m in messages)
        self._wire_model_safely(model, class_metadata)
        return model_reply(Action.MODIFY_MODEL, self.get_diagram_type(), model, combined)

    def _modification_failure_reply(
        self, exc, user_request, current_model, *, prepared=None, **kwargs
    ) -> dict[str, Any]:
        model = prepared[0]
        if isinstance(exc, ModelRefusal):
            logger.warning("[GUINoCode] generate_modification declined: %s", exc)
            return model_reply(Action.MODIFY_MODEL, self.get_diagram_type(), model, exc.user_message())
        # SAFETY: never destroy the existing GUI on failure. The model gave no
        # usable answer (an outage, a malformed reply), so other wording would not help.
        return model_reply(
            Action.MODIFY_MODEL,
            self.get_diagram_type(),
            model,
            (
                "I couldn't get an answer from the AI model, so I've left your GUI "
                "unchanged. Please try again in a moment."
            ),
        )

    def _modification_crash_reply(self, exc, user_request, current_model, *, prepared=None, **kwargs) -> dict[str, Any]:
        return model_reply(
            Action.MODIFY_MODEL,
            self.get_diagram_type(),
            prepared[0],
            (
                "I couldn't parse that GUI modification, but your existing model is "
                "safe and unchanged. Could you rephrase what you'd like to change?"
            ),
        )

    # ------------------------------------------------------------------
    # Modification helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _wire_model_safely(
        model: dict[str, Any],
        class_metadata: list[dict[str, Any]] | None,
    ) -> None:
        """Wire links and buttons like generation does; never fails the edit."""
        try:
            _wire_model_actions(model, class_metadata)
        except Exception:
            logger.warning("[GUINoCode] action pass on the GUI model failed", exc_info=True)

    @staticmethod
    def _find_sections(
        model: dict[str, Any],
        page_name: str,
        query: str,
        every: bool = False,
    ) -> list[tuple[list[Any], dict[str, Any]]]:
        """``(parent_list, section)`` for the sections *query* names on the page
        *page_name* (on every page when none has that name).

        An exact heading wins; otherwise a contained match, taken only when it
        is the one match unless *every* asks for all of them.
        """
        pages = [p for p in model.get("pages", []) if isinstance(p, dict)]
        named = [p for p in pages if _clean_text(p.get("name")).lower() == page_name.lower()]
        candidates = [
            (parent, comp)
            for page in (named or pages)
            for parent, _idx, comp in _iter_section_components(_ensure_page_wrapper(page))
        ]
        q = _clean_text(query).lower()
        # 'nav' / 'footer' name the page band, as the outline lists it.
        exact = (
            [band for page in (named or pages) for band in [_page_band(_ensure_page_wrapper(page), q)] if band]
            if q in ("nav", "footer")
            else []
        ) or [(parent, comp) for parent, comp in candidates if _section_label(comp).lower() == q]
        if exact:
            return exact
        loose = [(parent, comp) for parent, comp in candidates if _match_section(comp, query)]
        return loose if every or len(loose) == 1 else []

    def _rename_section(self, model: dict[str, Any], page_name: str, query: str, new_title: str) -> bool:
        return any(
            _set_section_heading(comp, new_title) for _parent, comp in self._find_sections(model, page_name, query)[:1]
        )

    def _recolor_section(self, model: dict[str, Any], page_name: str, query: str, color: str) -> bool:
        matches = self._find_sections(model, page_name, query, every=True)
        for _parent, comp in matches:
            style = comp.get("style")
            if not isinstance(style, dict):
                style = {}
                comp["style"] = style
            # Heroes use a gradient background; override with a solid color.
            style.pop("background", None)
            style["background-color"] = color
            # A background set in the element's own ``#id`` rule would still show.
            comp_id = (comp.get("attributes") or {}).get("id")
            for rule in model.get("styles") or []:
                if comp_id and _id_of_rule(rule) == comp_id and isinstance(rule.get("style"), dict):
                    rule["style"].pop("background", None)
                    rule["style"].pop("background-image", None)
        return bool(matches)

    def _recolor_page(self, model: dict[str, Any], page_names: list[str], color: str) -> None:
        """Set the page background color on every page wrapper."""
        for page in model.get("pages", []):
            if not isinstance(page, dict):
                continue
            wrapper = _ensure_page_wrapper(page)
            style = wrapper.get("style")
            if not isinstance(style, dict):
                style = {}
                wrapper["style"] = style
            style["background-color"] = color

    def _reorder_section(self, model: dict[str, Any], page_name: str, query: str, position: str) -> bool:
        """Move a section within its parent list: to the top or bottom, or one step up or down."""
        for parent, comp in self._find_sections(model, page_name, query)[:1]:
            idx = next(i for i, c in enumerate(parent) if c is comp)
            parent.pop(idx)
            target = {"top": 0, "up": max(idx - 1, 0), "down": idx + 1}.get(position, len(parent))
            parent.insert(target, comp)
            return True
        return False

    def _page_outline(self, model: dict[str, Any]) -> str:
        """Human-readable page/section outline for the modify prompt.

        Gives the LLM exact targets ('Home: Hero | Recent records | Footer')
        so edits land on the right section instead of a guessed one.
        """
        lines: list[str] = []
        for page in model.get("pages", []):
            if not isinstance(page, dict):
                continue
            name = _clean_text(page.get("name")) or "Page"
            labels: list[str] = []
            try:
                wrapper = _ensure_page_wrapper(page)
                bands = {id(band[1]) for kind in ("nav", "footer") for band in [_page_band(wrapper, kind)] if band}
                for _parent, _idx, comp in _iter_section_components(wrapper):
                    labels.append(_band_kind(comp) if id(comp) in bands else _section_label(comp))
            except Exception:
                pass
            lines.append(f"- {name}: " + (" | ".join(labels) if labels else "(empty)"))
        return "\n".join(lines) if lines else "- Home: (empty)"

    def _section_sources(
        self,
        model: dict[str, Any],
        class_metadata: list[dict[str, Any]] | None = None,
    ) -> str:
        """The markup of each section, for the modify prompt: what an
        edit_section starts from. A nav or footer already shown on another
        page is named, not repeated. Over the budget, the last pages are left out."""
        blocks: list[str] = []
        shown: dict[str, str] = {}
        used = 0
        class_names = {c["id"]: c["name"] for c in class_metadata or []}
        for page in model.get("pages", []):
            if not isinstance(page, dict):
                continue
            name = _clean_text(page.get("name")) or "Page"
            page_blocks: list[str] = []
            try:
                for _parent, _idx, comp in _iter_section_components(_ensure_page_wrapper(page)):
                    where = f"{name} / {_band_kind(comp) or _section_label(comp)}"
                    markup = components_to_html(comp, [], class_names)
                    if _band_kind(comp):
                        first = shown.setdefault(markup, where)
                        if first != where:
                            markup = f"(the same markup as {first})"
                    page_blocks.append(f"## {where}\n{markup}")
            except Exception:
                continue
            for block in page_blocks:
                used += len(block)
                if used > _SECTION_SOURCE_BUDGET:
                    return "\n\n".join(blocks + ["(the source of the remaining sections is not shown)"])
                blocks.append(block)
        return "\n\n".join(blocks)

    def _apply_modification_spec(
        self,
        model: dict[str, Any],
        spec: dict[str, Any],
        page_names: list[str],
        class_metadata: list[dict[str, Any]] | None,
    ) -> tuple:
        """Apply a parsed ``GUIModificationSpec`` dict to *model* in place.

        Returns ``(model, message)``. Never deletes the last remaining page.
        """
        operation = _clean_text(spec.get("operation"), fallback="append_section")
        default_page = page_names[0] if page_names else "Home"
        page_name = _sanitize_page_name(spec.get("pageName"), fallback=default_page)
        authored = spec.get("section") if isinstance(spec.get("section"), dict) else {}
        if _has_unusable_filter(authored.get("bind"), class_metadata):
            return model, _UNUSABLE_FILTER_MESSAGE
        taken = {_clean_text(page.get("name")).lower() for page in model.get("pages", []) if isinstance(page, dict)}

        if operation == "rename_page":
            new_page_name = _sanitize_page_name(spec.get("newPageName"), fallback=page_name)
            # Two pages of one name: every later edit would reach only the first.
            if new_page_name.lower() != page_name.lower() and new_page_name.lower() in taken:
                return model, (f"There is already a page named **{new_page_name}**. Your GUI is unchanged.")
            renamed = False
            for page in model.get("pages", []):
                if isinstance(page, dict) and _clean_text(page.get("name")).lower() == page_name.lower():
                    old_name, before = _clean_text(page.get("name")), _route_table(model)
                    page["name"] = new_page_name
                    page["route_path"] = f"/{re.sub(r'[^a-z0-9-]+', '-', new_page_name.lower()).strip('-') or 'page'}"
                    _retarget_links(model, before, page, old_name)
                    renamed = True
                    break
            if renamed:
                return model, f"Renamed the **{page_name}** page to **{new_page_name}**."
            # Don't claim success when no page matched (a real source of
            # "it said it renamed but nothing changed" reports).
            return model, (f"I couldn't find a page named **{page_name}** to rename. Your GUI is unchanged.")

        if operation == "add_page":
            new_page_name = _sanitize_page_name(spec.get("newPageName") or page_name, fallback="Page")
            section_spec = spec.get("section") if isinstance(spec.get("section"), dict) else None
            if new_page_name.lower() in taken:
                if not section_spec:
                    return model, (f"There is already a page named **{new_page_name}**. Your GUI is unchanged.")
                model = self._append_section(
                    model, new_page_name, _build_section_component(section_spec, class_metadata)
                )
                return model, (f"There is already a page named **{new_page_name}**, so I added the new section to it.")
            new_page = {
                "name": new_page_name,
                "route_path": f"/{re.sub(r'[^a-z0-9-]+', '-', new_page_name.lower()).strip('-') or 'page'}",
                "frames": [{"component": _new_page_wrapper(model)}],
            }
            model.setdefault("pages", []).append(new_page)
            if section_spec:
                model = self._append_section(
                    model, new_page_name, _build_section_component(section_spec, class_metadata)
                )
            return model, f"Added a new page named **{new_page_name}**."

        if operation == "remove_page":
            pages = [p for p in model.get("pages", []) if isinstance(p, dict)]
            filtered = [p for p in pages if _clean_text(p.get("name")).lower() != page_name.lower()]
            # SAFETY: never remove the last page — leave at least one.
            if filtered and len(filtered) < len(pages):
                before = _route_table(model)
                model["pages"] = filtered
                for gone in pages:
                    if not any(gone is kept for kept in filtered):
                        _drop_nav_entries(model, before, gone)
                _retarget_links(model, before)
                return model, f"Removed the **{page_name}** page from the GUI."
            return model, (
                f"I couldn't remove the **{page_name}** page (it either doesn't exist or "
                "it's the only page). Your GUI is unchanged."
            )

        if operation == "copy_section":
            return model, self._copy_section(
                model,
                page_name,
                _clean_text(spec.get("sectionTitle")),
                spec.get("targetPages"),
            )

        if operation == "rename_section":
            query = _clean_text(spec.get("sectionTitle"))
            new_title = _clean_text(spec.get("newSectionTitle"))
            if query and new_title and self._rename_section(model, page_name, query, new_title):
                return model, f"Renamed the **{query}** section to **{new_title}**."
            return model, (
                f"I couldn't find a section matching **{query or 'that'}** to rename. Your GUI is unchanged."
            )

        if operation == "recolor_section":
            query = _clean_text(spec.get("sectionTitle"))
            color = _resolve_color(spec.get("color"))
            if query and color and self._recolor_section(model, page_name, query, color):
                return model, f"Changed the **{query}** section color."
            return model, (
                f"I couldn't find a section matching **{query or 'that'}** to recolor. Your GUI is unchanged."
            )

        if operation == "recolor_page":
            color = _resolve_color(spec.get("color"))
            if color:
                self._recolor_page(model, page_names, color)
                return model, "Changed the GUI background color."
            return model, "I couldn't determine the requested color. Your GUI is unchanged."

        if operation == "reorder_section":
            query = _clean_text(spec.get("sectionTitle"))
            position = _clean_text(spec.get("position"), fallback="top")
            if query and self._reorder_section(model, page_name, query, position):
                where = f"to the **{position}** of the page" if position in ("top", "bottom") else f"**{position}**"
                return model, f"Moved the **{query}** section {where}."
            return model, (f"I couldn't find a section matching **{query or 'that'}** to move. Your GUI is unchanged.")

        if operation == "edit_section":
            query = _clean_text(spec.get("sectionTitle"))
            section_spec = spec.get("section") if isinstance(spec.get("section"), dict) else None
            if query and section_spec:
                for parent, comp in self._find_sections(model, page_name, query)[:1]:
                    bind = section_spec.get("bind")
                    # A rewrite that does not say keeps a read-only table read-only
                    if isinstance(bind, dict) and bind.get("editable") is None and _has_read_only_table(comp):
                        section_spec = {**section_spec, "bind": {**bind, "editable": False}}
                    idx = next(i for i, c in enumerate(parent) if c is comp)
                    kept: list[dict[str, Any]] = []
                    components_to_html(comp, kept)
                    parent[idx] = _keep_element(comp, _build_section_component(section_spec, class_metadata, kept))
                    return model, f"Updated the **{query}** section."
            return model, (f"I couldn't find a section matching **{query or 'that'}** to edit. Your GUI is unchanged.")

        if operation == "remove_section":
            query = _clean_text(spec.get("sectionTitle"))
            removed = self._remove_section(model, page_name, query)
            if removed:
                return model, f"Removed the **{query}** section."
            return model, (
                f"I couldn't find a section matching **{query or 'that'}** to remove. Your GUI is unchanged."
            )

        # Default: append_section
        section_spec = spec.get("section") if isinstance(spec.get("section"), dict) else {}
        section_component = _build_section_component(section_spec, class_metadata)
        model = self._append_section(model, page_name, section_component)
        return model, f"Added a new section to the **{page_name}** page."

    def _copy_section(
        self,
        model: dict[str, Any],
        page_name: str,
        query: str,
        target_names: Any,
    ) -> str:
        """Copy the section *query* names from the page *page_name* (from any
        page when it is not there) to the pages *target_names*, or to every
        other page. A nav goes to the top and a footer to the bottom; a page's
        own nav, footer or section of the same heading is replaced, not doubled."""
        found = self._find_sections(model, page_name, query) or self._find_sections(model, "", query)
        if not query or not found:
            return f"I couldn't find a section matching **{query or 'that'}** to copy. Your GUI is unchanged."
        src = found[0][1]
        table = _route_table(model)
        src_page, src_route = next(
            (page, route)
            for page, route in table
            if any(node is src for node in _walk_nodes(_ensure_page_wrapper(page)))
        )
        asked = [
            _clean_text(name) for name in (target_names if isinstance(target_names, list) else []) if _clean_text(name)
        ]
        wanted = [name.lower() for name in asked]
        page_names = {_clean_text(page.get("name")).lower() for page, _route in table}
        missing = [name for name in asked if name.lower() not in page_names]
        note = f" There is no page named {', '.join(f'**{name}**' for name in missing)}." if missing else ""
        targets = [
            (page, route)
            for page, route in table
            if page is not src_page and (not wanted or _clean_text(page.get("name")).lower() in wanted)
        ]
        kind = _band_kind(src)
        label = _section_label(src).lower() if _section_has_heading(src) else None
        what = {"nav": "navigation bar", "footer": "footer"}.get(kind) or f"**{query}** section"
        source_name = _clean_text(src_page.get("name"))
        if not targets:
            if missing:
                return f"There is no page named {', '.join(f'**{name}**' for name in missing)}. Your GUI is unchanged."
            return f"I couldn't find another page to copy the {what} to. Your GUI is unchanged."
        # A full-width section above the source's <main> (a hero) goes above the target's.
        src_top = _ensure_page_wrapper(src_page)["components"]
        at = next((i for i, c in enumerate(src_top) if c is src), None)
        above_main = at is not None and any(_is_main(c) for c in src_top[at + 1 :])

        routes = {route: {"name": _clean_text(page.get("name"))} for page, route in table}
        copied: list[str] = []
        replaced: list[str] = []
        for page, route in targets:
            wrapper = _ensure_page_wrapper(page)
            # A page the nav does not list (one of this batch, or one it left
            # out) gets an entry, so the active look has one to move to.
            seed = copy.deepcopy(src)
            for nav in _navs(seed):
                _list_pages(nav, routes, src_route, [{"name": routes[route]["name"], "route": route}])
            twin = _band_copy(seed, routes, src_route, route)
            old = (
                _page_band(wrapper, kind)
                if kind
                else next(
                    (
                        (parent, comp)
                        for parent, _i, comp in _iter_section_components(wrapper)
                        if label and _section_has_heading(comp) and _section_label(comp).lower() == label
                    ),
                    None,
                )
            )
            if old and _without_ids(old[1], model) == _without_ids(twin, model):
                continue
            if (
                not kind
                and not label
                and any(
                    _without_ids(comp, model) == _without_ids(twin, model)
                    for _p, _i, comp in _iter_section_components(wrapper)
                )
            ):
                # No heading to find it by: an equal section is this one.
                continue
            _fresh_ids(twin, model)
            if old:
                parent, gone = old
                parent[next(i for i, c in enumerate(parent) if c is gone)] = twin
                _drop_id_rules(gone, model)
                replaced.append(_clean_text(page.get("name")))
            elif kind:
                _place_band(model, wrapper, twin, kind, _shell_holding(_ensure_page_wrapper(src_page), src))
            else:
                top = wrapper["components"]
                main_at = next((i for i, c in enumerate(top) if _is_main(c)), None)
                if above_main and main_at is not None:
                    top.insert(main_at, twin)
                else:
                    self._append_section(model, _clean_text(page.get("name")), twin)
            copied.append(_clean_text(page.get("name")))
        if not copied:
            return (
                f"The {what} of **{source_name}** is already on "
                f"{'those pages' if wanted else 'every other page'}. Your GUI is unchanged.{note}"
            )
        return (
            f"Copied the {what} from **{source_name}** to "
            + ", ".join(f"**{name}**" for name in copied)
            + "."
            + (f" It replaced the one already on {', '.join(f'**{name}**' for name in replaced)}." if replaced else "")
            + note
        )

    def _remove_section(self, model: dict[str, Any], page_name: str, query: str) -> bool:
        if not query:
            return False
        for parent, comp in self._find_sections(model, page_name, query)[:1]:
            parent.pop(next(i for i, c in enumerate(parent) if c is comp))
            return True
        return False
