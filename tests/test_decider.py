"""Unit tests for the OpenRouter decision-model client (no network)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from server.decider import (
    _KEEP_QUESTION,
    _SPIRIT_QUESTIONS,
    PROMPT_VERSION,
    SPIRIT_PROMPT_VERSION,
    Decision,
    FakeDecider,
    OpenRouterDecider,
    SpiritDecision,
    decision_from_payload,
    spirit_from_payload,
)
from server.matcher import match_post


def test_prompt_rejects_socialize_all_housing_foil() -> None:
    keep = _KEEP_QUESTION['keep']
    note = 'socialize all housing'
    assert note in keep['instructions'].lower()
    assert 'out of scope' in keep['instructions'].lower()
    assert note in keep['criteria']['false'].lower()
    assert 'tenant ownership' in keep['criteria']['false'].lower()


def test_prompt_excludes_biological_mutualism() -> None:
    keep = _KEEP_QUESTION['keep']
    note = 'biological mutualism (symbiosis between species)'
    assert note in keep['instructions'].lower()
    assert 'out of scope' in keep['instructions'].lower()
    assert note in keep['criteria']['false'].lower()


def test_prompt_rejects_commercial_peoples_bank_earnings() -> None:
    keep = _KEEP_QUESTION['keep']
    assert PROMPT_VERSION == 'institution-keep-v10'
    instructions = keep['instructions'].lower()
    false_criteria = keep['criteria']['false'].lower()
    assert "people's bank" in instructions
    assert 'peoples bank' in instructions
    assert 'quarterly profit' in instructions
    assert 'out of scope' in instructions
    assert "proudhon's bank of the people" in instructions
    assert 'mutual credit stay in scope' in instructions
    assert "people's bank" in false_criteria
    assert 'peoples bank' in false_criteria
    assert 'not about mutual credit' in false_criteria


def test_prompt_keeps_member_dues_against_ad_platforms() -> None:
    keep = _KEEP_QUESTION['keep']
    assert PROMPT_VERSION == 'institution-keep-v10'
    true_criteria = keep['criteria']['true'].lower()
    assert 'member dues fund the service' in true_criteria
    assert 'ad-funded platform' in true_criteria


def test_prompt_rejects_share_offers_and_land_trust_name_drops() -> None:
    keep = _KEEP_QUESTION['keep']
    assert PROMPT_VERSION == 'institution-keep-v10'
    instructions = keep['instructions'].lower()
    false_criteria = keep['criteria']['false'].lower()
    assert 'share offer is out of scope' in instructions
    assert 'bipartisan building reform' in instructions
    assert 'holds land for occupancy stays in scope' in instructions
    assert 'co-operative share offer' in false_criteria
    assert 'bipartisan building reform' in false_criteria


def test_prompt_rejects_wildlife_captions_and_coop_gags() -> None:
    keep = _KEEP_QUESTION['keep']
    assert PROMPT_VERSION == 'institution-keep-v10'
    instructions = keep['instructions'].lower()
    false_criteria = keep['criteria']['false'].lower()
    assert 'interspecies' in instructions
    assert 'trail camera' in instructions
    assert 'punchline' in instructions
    assert 'cooperative as the gag' in instructions
    assert 'interspecies cooperation' in false_criteria
    assert 'cooperative as the gag' in false_criteria


def test_prompt_keeps_spooner_on_resisting_injustice() -> None:
    keep = _KEEP_QUESTION['keep']
    assert PROMPT_VERSION == 'institution-keep-v10'
    instructions = keep['instructions'].lower()
    kept = keep['criteria']['true'].lower()  # // pragma: allowlist secret
    assert 'lysander spooner on resisting injustice stays in scope' in instructions
    assert 'does not celebrate violence' in instructions
    assert 'lysander spooner on non-violent resistance stays in scope' in kept


def test_prompt_rejects_social_club_invites() -> None:
    keep = _KEEP_QUESTION['keep']
    assert PROMPT_VERSION == 'institution-keep-v10'
    assert 'fandom, roleplay, and adult social-club invites' in keep['instructions'].lower()
    assert 'vrchat' in keep['criteria']['false'].lower()
    assert 'roleplay packs' in keep['criteria']['false'].lower()


def test_decision_from_payload_thresholds_noul() -> None:
    payload = {'answers': {'keep': {'type': 'noul', 'noul': 0.62}}}
    assert decision_from_payload(payload, keep_min=0.5) == Decision(True, 0.62)
    assert decision_from_payload(payload, keep_min=0.7) == Decision(False, 0.62)


def test_decision_from_payload_rejects_unusable_body() -> None:
    with pytest.raises(ValueError, match='noul'):
        decision_from_payload(
            {'answers': {'keep': {'type': 'choice', 'choice': 'yes'}}},
            keep_min=0.5,
        )


def test_openrouter_decider_uses_injected_judge() -> None:
    seen: list[tuple[str, list[str]]] = []

    def judge(text: str, images: Sequence[str]) -> dict[str, object]:
        seen.append((text, list(images)))
        return {'answers': {'keep': {'type': 'noul', 'noul': 0.2}}}

    decider = OpenRouterDecider(api_key='test', keep_min=0.5, _judge=judge)
    decision = decider.decide('Mutual credit for neighbors.')
    assert decision == Decision(False, 0.2)
    assert seen == [('Mutual credit for neighbors.', [])]
    assert decider.decide('Mutual credit for neighbors.') == Decision(False, 0.2)
    assert len(seen) == 1


def test_decider_rejects_strong_positive() -> None:
    result = match_post(
        'Mutual credit clearing beats landlord title.',
        decider=FakeDecider(keep=False),
    )
    assert result.matched is False
    assert result.reason.startswith('decision_reject:strong_positive:')


def test_decider_keeps_strong_positive() -> None:
    result = match_post(
        'Mutual credit clearing beats landlord title.',
        decider=FakeDecider(keep=True, score=0.88),
    )
    assert result.matched is True
    assert result.reason == 'decision_keep:strong_positive:0.880'


def test_ambiguous_leftover_skips_decider() -> None:
    result = match_post(
        'Our co-op shares tools citywide and refuses landlords.',
        decider=FakeDecider(keep=True),
    )
    assert result.matched is False
    assert result.reason == 'ambiguous_no_context:co-op'


def test_soft_prior_candidate_is_filtered() -> None:
    did = 'did:plc:softpriortest0000000000001'
    kept = match_post(
        'Direct action works when neighbors show up.',
        author_did=did,
        soft_prior_dids={did},
        decider=FakeDecider(keep=True, score=0.8),
    )
    assert kept.matched is True
    assert kept.reason == 'decision_keep:soft_prior_ambiguous:direct action:0.800'

    rejected = match_post(
        'Direct action works when neighbors show up.',
        author_did=did,
        soft_prior_dids={did},
        decider=FakeDecider(keep=False, score=0.1),
    )
    assert rejected.matched is False
    assert rejected.reason.startswith('decision_reject:soft_prior_ambiguous:direct action:')


def test_openrouter_decider_sends_image_parts_and_keeps_text_state(monkeypatch) -> None:
    import json

    captured: list[dict[str, object]] = []

    class _Response:
        def read(self) -> bytes:
            return b'{"answers":{"keep":{"type":"noul","noul":0.2}}}'

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def fake_urlopen(request, timeout: float) -> _Response:
        del timeout
        captured.append(json.loads(request.data.decode()))
        return _Response()

    monkeypatch.setattr('server.decider.urllib.request.urlopen', fake_urlopen)
    url = 'data:image/jpeg;base64,' + ('A' * 16)
    decider = OpenRouterDecider(api_key='test', timeout_s=8)

    text_only = decider.decide('Mutual credit for neighbors.')
    assert text_only == Decision(False, 0.2)
    assert captured[0]['state'] == {'post': 'Mutual credit for neighbors.'}

    with_image = decider.decide(
        'Mutual credit for neighbors.',
        images=[url, 'https://evil.example/a.jpg', url],
    )
    assert with_image == Decision(False, 0.2)
    assert captured[1]['state'] == {
        'post': 'Mutual credit for neighbors.',
        'images': [{'type': 'image_url', 'image_url': {'url': url}}],
    }
    assert decider.decide('Mutual credit for neighbors.', images=[url]) == Decision(False, 0.2)
    assert len(captured) == 2


def test_match_post_passes_embed_images_to_decider(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_urls(embed: object, *, author_did: str | None) -> list[str]:
        seen['embed'] = embed
        seen['author_did'] = author_did
        return ['data:image/jpeg;base64,YQ==']

    monkeypatch.setattr('server.matcher.image_data_urls', fake_urls)

    class _Spy:
        def decide(self, haystack: str, *, images: Sequence[str] | None = None) -> Decision:
            seen['haystack'] = haystack
            seen['images'] = images
            return Decision(True, 0.8)

    result = match_post(
        'Mutual credit clearing beats landlord title.',
        author_did='did:plc:abc123',
        embed={'$type': 'app.bsky.embed.images'},
        decider=_Spy(),
    )
    assert result.matched is True
    assert seen['author_did'] == 'did:plc:abc123'
    assert seen['images'] == ['data:image/jpeg;base64,YQ==']
    assert 'Mutual credit' in str(seen['haystack'])


def test_match_post_without_decider_does_not_fetch_images(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(embed: object, *, author_did: str | None) -> list[str]:
        del embed, author_did
        raise AssertionError('image fetch on the regex floor')

    monkeypatch.setattr('server.matcher.image_data_urls', boom)
    result = match_post(
        'Mutual credit clearing beats landlord title.',
        embed={'$type': 'app.bsky.embed.images'},
    )
    assert result.matched is True
    assert result.reason == 'strong_positive'


def test_spirit_questions_name_the_explainer_path() -> None:
    assert SPIRIT_PROMPT_VERSION == 'spirit-account-v3'
    account = _SPIRIT_QUESTIONS['account']
    assert 'plain language' in account['instructions']
    assert 'broke ground' in account['instructions']
    assert 'grant' in account['criteria']['false']
    spirit = _SPIRIT_QUESTIONS['spirit']
    assert 'personal diary' in spirit['instructions']
    assert 'hypothetical repair cafe' in spirit['instructions']
    assert 'tool library' in spirit['instructions']
    assert 'errand list' in spirit['instructions']
    assert 'plant-milk anecdote' in spirit['instructions']
    assert 'out of scope' in spirit['instructions']
    assert 'hypothetical example of another model' in spirit['criteria']['false']
    assert 'plant-milk anecdote' in spirit['criteria']['false']
    assert 'street charity' in spirit['criteria']['false']
    lift = _SPIRIT_QUESTIONS['lift']
    assert 'Warmth alone is not lift' in lift['instructions']
    assert 'errand anecdote' in lift['criteria']['false']
    assert set(_SPIRIT_QUESTIONS) == {'spirit', 'voice', 'account', 'lift'}


def test_spirit_from_payload_and_admission() -> None:
    payload = {
        'answers': {
            'spirit': {'type': 'noul', 'noul': 0.92},
            'voice': {'type': 'noul', 'noul': 0.05},
            'account': {'type': 'noul', 'noul': 0.96},
            'lift': {'type': 'noul', 'noul': 0.86},
        }
    }
    decision = spirit_from_payload(payload)
    assert decision == SpiritDecision(spirit=0.92, voice=0.05, account=0.96, lift=0.86)
    assert decision.admission() == (True, 'spirit_account:0.960')

    with pytest.raises(ValueError, match='missing voice'):
        spirit_from_payload({'answers': {'spirit': {'type': 'noul', 'noul': 0.9}}})


def test_openrouter_decider_sends_spirit_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    captured: list[dict[str, Any]] = []

    class _Response:
        def read(self) -> bytes:
            return (
                b'{"answers":{"spirit":{"type":"noul","noul":0.9},'
                b'"voice":{"type":"noul","noul":0.2},'
                b'"account":{"type":"noul","noul":0.91},'
                b'"lift":{"type":"noul","noul":0.8}}}'
            )

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def fake_urlopen(request, timeout: float) -> _Response:
        del timeout
        captured.append(json.loads(request.data.decode()))
        return _Response()

    monkeypatch.setattr('server.decider.urllib.request.urlopen', fake_urlopen)
    decider = OpenRouterDecider(api_key='test', timeout_s=8)
    first = decider.decide_spirit('In cohousing, common meals make neighbors easy to find.')
    second = decider.decide_spirit('In cohousing, common meals make neighbors easy to find.')
    assert first is not None and first.admission()[0] is True
    assert second == first
    assert len(captured) == 1
    assert set(captured[0]['questions']) == {'spirit', 'voice', 'account', 'lift'}


def test_unavailable_decider_drops_candidate() -> None:
    from server.decider import UnavailableDecider

    result = match_post(
        'Mutual credit clearing beats landlord title.',
        decider=UnavailableDecider(),
    )
    assert result.matched is False
    assert result.reason == 'decision_unscored:strong_positive'
