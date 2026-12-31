import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from server.allowlists import (
    load_allowlist_dids,
    load_allowlist_handles,
    load_blocklist_dids,
    load_blocklist_handles,
)
from server.decider import Decision, SpiritDecision, UnavailableDecider
from server.matcher import extract_alt_text, is_opaque_record_embed, match_post

ALL_CASES = json.loads(
    (Path(__file__).resolve().parents[1] / 'data' / 'eval_cases.json').read_text(encoding='utf-8')
)
CASES = [c for c in ALL_CASES if c.get('regression', True)]

ALLOWLIST_HANDLES = load_allowlist_handles()
ALLOWLIST_DIDS = load_allowlist_dids()
BLOCKLIST_HANDLES = load_blocklist_handles()
BLOCKLIST_DIDS = load_blocklist_dids()


@pytest.mark.parametrize('case', CASES, ids=[c['id'] for c in CASES])
def test_eval_case(case: dict[str, Any]) -> None:
    soft_prior_dids: set[str] = set()
    if case.get('soft_prior') and case.get('author_did'):
        soft_prior_dids.add(str(case['author_did']))
    langs = case.get('langs')
    result = match_post(
        case.get('text', ''),
        alt_text=case.get('alt_text', ''),
        langs=langs if isinstance(langs, list) else None,
        author_did=case.get('author_did'),
        author_handle=case.get('author_handle'),
        allowlist_dids=ALLOWLIST_DIDS,
        allowlist_handles=ALLOWLIST_HANDLES,
        blocklist_dids=BLOCKLIST_DIDS,
        blocklist_handles=BLOCKLIST_HANDLES,
        soft_prior_dids=soft_prior_dids,
        embed=case.get('embed'),
    )
    assert result.matched is bool(case['expected']), (
        f'{case["id"]}: expected={case["expected"]} got={result.matched} '
        f'reason={result.reason} note={case.get("note")}'
    )


def test_soft_prior_unlocks_bare_ambiguous_not_hard_negative() -> None:
    did = 'did:plc:softpriortest0000000000001'
    priors = {did}
    keep = match_post(
        'Direct action works when neighbors show up.',
        author_did=did,
        soft_prior_dids=priors,
    )
    assert keep.matched is True
    assert keep.reason == 'soft_prior_ambiguous:direct action'

    drop = match_post(
        'Direct action works when neighbors show up.',
        author_did=did,
        soft_prior_dids=set(),
    )
    assert drop.matched is False
    assert drop.reason == 'ambiguous_no_context:direct action'

    blocked = match_post(
        'Ancap tip: privatization fixes everything.',
        author_did=did,
        soft_prior_dids=priors,
    )
    assert blocked.matched is False
    assert blocked.reason in {'hard_negative', 'entity_out_of_scope:anarcho_capitalism'}


def test_allowlist_did_matches_without_handle_or_keywords() -> None:
    did = 'did:plc:allowlisttest00000000000001'
    result = match_post(
        'Thanks for reading — more updates tomorrow.',
        author_did=did,
        allowlist_dids={did},
        allowlist_handles=set(),
    )
    assert result.matched is True
    assert result.reason == 'allowlist_did'


def test_blocklist_drops_even_with_strong_text() -> None:
    result = match_post(
        'Proudhonian mutualism reading group on mutual credit tonight.',
        author_did='did:plc:blocklisted00000000000001',
        author_handle='blocked.bsky.social',
        blocklist_dids={'did:plc:blocklisted00000000000001'},
        blocklist_handles={'blocked.bsky.social'},
    )
    assert result.matched is False
    assert result.reason == 'blocklist_did'

    by_handle = match_post(
        'Proudhonian mutualism reading group on mutual credit tonight.',
        author_handle='blocked.bsky.social',
        blocklist_handles={'blocked.bsky.social'},
    )
    assert by_handle.matched is False
    assert by_handle.reason == 'blocklist_handle'


def test_blocklist_beats_allowlist() -> None:
    did = 'did:plc:allowandblock00000000000001'
    result = match_post(
        'Our newsletter is out for subscribers.',
        author_did=did,
        allowlist_dids={did},
        blocklist_dids={did},
    )
    assert result.matched is False
    assert result.reason == 'blocklist_did'


def test_event_in_scope_venue_requires_cue_and_venue() -> None:
    keep = match_post('Really Really Free Market this Saturday in the park — bring what you can.')
    assert keep.matched is True
    assert keep.reason == 'strong_positive'

    no_cue = match_post('The really really free market archive needs a new index.')
    assert no_cue.matched is False

    off_topic = match_post('Tickets on sale for Saturday comedy night at The Fillmore. Doors at 7.')
    assert off_topic.matched is False


def test_critique_of_ancap_still_keeps() -> None:
    result = match_post(
        'Mutualism is not anarcho-capitalism. Mutual credit abolishes capitalist title.'
    )
    assert result.matched is True
    assert result.reason in {'strong_positive_over_negative', 'strong_positive'}


def test_bare_mutual_aid_does_not_keep() -> None:
    result = match_post(
        'Neighborhood mutual aid fridge restocked — take what you need, share what you can.'
    )
    assert result.matched is False


def test_mutual_aid_with_mutualist_economics_keeps() -> None:
    result = match_post(
        'Neighborhood mutual aid pairs with mutual credit so reciprocity is not charity.'
    )
    assert result.matched is True


def test_bookchin_and_institutions_keep() -> None:
    municipal = match_post(
        "Bookchin's libertarian municipalism treats the city assembly as government."
    )
    assert municipal.matched is True
    assert municipal.reason == 'strong_positive'

    rojava = match_post("The Rojava commune runs a bakery cooperative and a women's council.")
    assert rojava.matched is True
    assert rojava.reason.startswith('ambiguous_with_context:')

    critique = match_post('Bookchin rejected armed struggle in favor of the municipal assembly.')
    assert critique.matched is True
    assert critique.reason == 'strong_positive_over_negative'


def test_social_club_invite_does_not_keep_ideology_namedrop() -> None:
    drop = match_post(
        'Our political foundation is communalism, libertarian municipalism, '
        'and democratic confederalism.',
        alt_text=(
            'Come join your wolf goddess’s pack. This 18+ community hangs out '
            'in VRChat. Join the Discord server — a little communal shrine.'
        ),
    )
    assert drop.matched is False
    assert drop.reason == 'hard_negative'

    keep = match_post(
        "Bookchin's libertarian municipalism treats the city assembly as a way "
        'to govern without the nation-state.'
    )
    assert keep.matched is True
    assert keep.reason == 'strong_positive'


def test_commercial_peoples_bank_earnings_drop() -> None:
    earnings = match_post(
        'Peoples Bank turns $1.4 million profit in third quarter https://ift.tt/x1GHMqB'
    )
    assert earnings.matched is False
    assert earnings.reason == 'hard_negative'

    dividends = match_post("People's Bank declared a dividend for shareholders this morning.")
    assert dividends.matched is False
    assert dividends.reason == 'hard_negative'

    institution = match_post(
        "Proudhon's People's Bank issued mutual credit, not a profit every quarter."
    )
    assert institution.matched is True

    bare = match_post("The People's Bank is a mutual credit desk for the neighborhood.")
    assert bare.matched is True
    assert bare.reason == 'strong_positive'


def test_socialize_all_housing_drops_proudhon_foil() -> None:
    jacobin = match_post(
        'Socialize All Housing. Arthur Mülberger, drawing on Pierre-Joseph Proudhon, '
        'offered tenants a path to become owners.'
    )
    assert jacobin.matched is False
    assert jacobin.reason == 'hard_negative'

    rebuttal = match_post(
        'Proudhon rejected the call to socialize all housing in favor of occupancy-and-use.'
    )
    assert rebuttal.matched is True

    commune = match_post(
        'Kropotkin argued the federated commune should socialize all housing as common heritage.'
    )
    assert commune.matched is True


def test_institution_collisions_and_offensive_violence_drop() -> None:
    academic = match_post('Social ecology is an interesting academic field.')
    assert academic.matched is False

    systems = match_post(
        'Social-ecological systems research shows how fisheries respond to climate stress.'
    )
    assert systems.matched is False

    sectarian = match_post('Communalism is tearing the election apart along religious lines.')
    assert sectarian.matched is False

    brussels = match_post('EU confederalism is the debate over sovereignty in Brussels.')
    assert brussels.matched is False

    war = match_post('Rojava forces launched an offensive across the river last night.')
    assert war.matched is False

    martyrs = match_post('Democratic confederalism honors the martyrs of the offensive.')
    assert martyrs.matched is False
    assert martyrs.reason == 'hard_negative'


def test_ambiguous_co_op_stays_on_the_regex_floor() -> None:
    from server.decider import FakeDecider

    result = match_post(
        'Our co-op shares tools citywide and refuses landlords.',
        decider=FakeDecider(keep=True),
    )
    assert result.matched is False
    assert result.reason == 'ambiguous_no_context:co-op'


def test_food_and_nonprofit_coops_are_strong_and_game_co_op_stays_dropped() -> None:
    food = match_post(
        'The Canberra Food Co-op has been a food cooperative for fifty years, '
        'dividing bulk orders among members.'
    )
    assert food.matched is True
    assert food.reason == 'strong_positive'

    nonprofit = match_post(
        'Link title only.',
        alt_text=(
            'What if social media was a nonprofit co-op? CoSocial is a '
            'self-funding, self-governing Mastodon cooperative.'
        ),
    )
    assert nonprofit.matched is True
    assert nonprofit.reason == 'strong_positive'

    game = match_post('Loot-shooter chaos with online co-op for 2-4 players.')
    assert game.matched is False
    assert game.reason == 'ambiguous_no_context:co-op'

    supermarket = match_post(
        "Hilltop honey beat Rowse, Aldi, Co-op and Sainsbury's in a taste test."
    )
    assert supermarket.matched is False

    snark = match_post(
        'The worker run co-op game dev laid off workers and called it a labor victory.'
    )
    assert snark.matched is False
    assert snark.reason == 'ambiguous_no_context:co-op'

    grocery = match_post(
        'vtdigger.org/2026/10/31/u...',
        alt_text=(
            'Upper Valley’s member-owned co-op battles rising food prices - VTDigger '
            'The grocery cooperative is struggling to stick to its roots and '
            'keep prices affordable.'
        ),
    )
    assert grocery.matched is True
    assert grocery.reason == 'strong_positive'

    grocery_coop = match_post('The neighborhood grocery co-op kept member prices below the chain.')
    assert grocery_coop.matched is True
    assert grocery_coop.reason == 'strong_positive'

    cooperation = match_post(
        'Nonprofit cooperation between the two agencies improved the grant process.'
    )
    assert cooperation.matched is False

    grocery_cooperation = match_post(
        'Grocery cooperation between the two chains improved the supply contract.'
    )
    assert grocery_cooperation.matched is False

    charter = match_post(
        'Democracy is not only for governments. We govern our AI use together '
        'according to a cooperative charter: '
        'https://git.inference.coop/co-op/docs/src/branch/main/charter.md '
        'What policies would you want around this technology?'
    )
    assert charter.matched is True
    assert charter.reason == 'entity_in_scope:inference_cooperative'

    charter_phrase = match_post('We govern our AI use together according to a cooperative charter.')
    assert charter_phrase.matched is True
    assert charter_phrase.reason == 'strong_positive'

    charter_school = match_post('The Cooperative Charter School announced a bake sale for Friday.')
    assert charter_school.matched is False

    charter_academy = match_post(
        'Families toured the Cooperative Charter Academy before the open house.'
    )
    assert charter_academy.matched is False


def test_worker_owned_farming_and_housing_coops_are_strong() -> None:
    worker_owned = match_post(
        'workers in the charity rating industry should transform their workplace '
        'into a worker-owned cooperative'
    )
    assert worker_owned.matched is True
    assert worker_owned.reason == 'strong_positive'

    workplace = match_post(
        'sometimes i forget i work with a "worker-owned cooperative of abolitionists" '
        'and the mission statement is longer than the shift'
    )
    assert workplace.matched is True
    assert workplace.reason == 'strong_positive'

    owned_company = match_post(
        'The worker-owned company laid off staff and called the remaining shop a team.'
    )
    assert owned_company.matched is False

    farming = match_post(
        'High point was visiting the Burin Land and Farming Cooperative in Palestine, '
        'which works on local food sovereignty.'
    )
    assert farming.matched is True
    assert farming.reason == 'strong_positive'

    farming_game = match_post('Stardew farming co-op with four friends until the asteroid hits.')
    assert farming_game.matched is False

    agricole = match_post(
        'Face à la crise du maïs à Kananga, une coopérative agricole lance sa récolte '
        'sur le marché au prix social.'
    )
    assert agricole.matched is True
    assert agricole.reason == 'strong_positive'

    loomio = match_post(
        'A retrospective of my time supporting the founding of the Loomio Cooperative.'
    )
    assert loomio.matched is True
    assert loomio.reason == 'strong_positive'

    loomio_tool = match_post('We ran the book club poll on Loomio and closed it at nine.')
    assert loomio_tool.matched is False

    homeowner = match_post(
        'Each put down $10,000 and became a homeowner at C Street Co-op, '
        'about $800 a month against $1,400 rent.'
    )
    assert homeowner.matched is True
    assert homeowner.reason == 'strong_positive'

    game = match_post('Loot-shooter chaos with online co-op for 2-4 players.')
    assert game.matched is False

    shifts = match_post(
        'Here are the next set of volunteer labour shifts available at Karma Co-op '
        'for store opening, closing and cashier duty.'
    )
    assert shifts.matched is True
    assert shifts.reason == 'strong_positive'

    producers = match_post(
        'Les producteurs d’oignon de Pitoa se sont regroupés autour de Riskou Djarné, '
        'une coopérative créée en 2015 avec conseil d’administration.'
    )
    assert producers.matched is True
    assert producers.reason == 'strong_positive'

    cooperation = match_post(
        'Worker-owned cooperation between the two agencies improved the grant process.'
    )
    assert cooperation.matched is False


def test_plural_workers_software_and_french_coops_are_strong() -> None:
    workers = match_post('To me Socialism is just another word for Workers cooperative.')
    assert workers.matched is True
    assert workers.reason == 'strong_positive'

    workers_apostrophe = match_post("The workers' co-op bought the lathe with member shares.")
    assert workers_apostrophe.matched is True
    assert workers_apostrophe.reason == 'strong_positive'

    software = match_post(
        'Hey folks! I was wondering if any oomfs know about running a sottware cooperative? '
        'Legal / social / financial structure, day to day, how to get started, whatever.'
    )
    assert software.matched is True
    assert software.reason == 'strong_positive'

    software_hyphen = match_post('We are starting a software co-op for the studio tools.')
    assert software_hyphen.matched is True
    assert software_hyphen.reason == 'strong_positive'

    software_cooperation = match_post(
        'The agencies signed a software cooperation agreement and a grant.'
    )
    assert software_cooperation.matched is False

    shop = match_post(
        'Vous voulez faire vos courses dans une coopérative engagée '
        'au centre ville de Strasbourg ? Venez vous renseigner au magasin Coopalim'
    )
    assert shop.matched is True
    assert shop.reason == 'strong_positive'

    platform = match_post(
        'One of our members is Platformcoops in Germany. '
        'We design and support cooperative systems that redistribute ownership.'
    )
    assert platform.matched is True
    assert platform.reason == 'strong_positive'

    platform_agreement = match_post(
        'The ministries signed a platform cooperation agreement on data sharing.'
    )
    assert platform_agreement.matched is False

    rehab = match_post(
        'Portrait de ce Stéphanois, qui préside une coopérative qui réhabilite des appartements '
        'pour les mettre à disposition des plus fragiles.'
    )
    assert rehab.matched is True
    assert rehab.reason == 'strong_positive'

    farming = match_post(
        'Ghassan Najjar, co-founder of Burin’s Land and Farming Agricultural Cooperative, '
        'was arrested for peaceful activism to protect the olive harvest.'
    )
    assert farming.matched is True
    assert farming.reason == 'strong_positive'

    inference = match_post(
        'A bit of a milestone!',
        alt_text='101 members of the Inference Cooperative!',
    )
    assert inference.matched is True
    assert inference.reason == 'entity_in_scope:inference_cooperative'

    milestone_alone = match_post('A bit of a milestone!')
    assert milestone_alone.matched is False

    supermarket = match_post(
        'The Co-op was originally membership owned and members used to get a divi. '
        'If it is still member owned it might be an alternative to the big guys.'
    )
    assert supermarket.matched is False

    invest = match_post(
        'La coopérative TyGAMES c’est pour très bientôt ! '
        'Il faudrait encore 23 parts sociales souscrites. Investir. Rejoindre la coopérative.'
    )
    assert invest.matched is False

    research = match_post(
        'The hemp industry applied for a government grant to set up a Cooperative Research Centre.'
    )
    assert research.matched is False

    game = match_post('EXIT: The Game — Family Game Cooperative Game Puzzle a Day Escape Room')
    assert game.matched is False


def test_named_cooperative_forms_from_the_floor_are_strong() -> None:
    mondragon = match_post(
        "Spain's Mondragon cooperative group employs over 71,000 people. "
        'Built around worker cooperation, not billionaire ownership.'
    )
    assert mondragon.matched is True
    assert mondragon.reason == 'strong_positive'

    farmers = match_post(
        'Farmer cooperatives must be prepared for crises, not only for bigger markets.'
    )
    assert farmers.matched is True
    assert farmers.reason == 'strong_positive'

    processor = match_post(
        'Glacier Processing Cooperative is upgrading its plant to better serve producers.'
    )
    assert processor.matched is True
    assert processor.reason == 'strong_positive'

    bookshop = match_post(
        'our bookshop cooperative had its AGM and voted to become a not-for-profit '
        'so the surplus keeps a bookshop in the area'
    )
    assert bookshop.matched is True
    assert bookshop.reason == 'strong_positive'

    media = match_post(
        '1 hour webinar about the project',
        alt_text=('Media co-ops: How journalists and news organizations are building together'),
    )
    assert media.matched is True
    assert media.reason == 'strong_positive'

    social_media = match_post('Our social media co-op campaign ships the app on Friday.')
    assert social_media.matched is False

    gallery = match_post(
        'Sylvia Sleigh painted the members of the longest running all-female '
        'artists cooperative gallery in the US.'
    )
    assert gallery.matched is True
    assert gallery.reason == 'strong_positive'

    joined = match_post("I've officially become a member of a co-op art gallery.")
    assert joined.matched is True
    assert joined.reason == 'strong_positive'

    umbrella = match_post(
        'Are there any cooperative umbrella orgs that offer benefits and payroll '
        'to enrolled freelancer members?'
    )
    assert umbrella.matched is True
    assert umbrella.reason == 'strong_positive'

    lab = match_post('Wish we can start our own non-profit/cooperative lab testing service in BC.')
    assert lab.matched is True
    assert lab.reason == 'strong_positive'

    farms = match_post(
        'Knouse Foods is a co-op of just over 100 family farms — 15,000 acres of apples.'
    )
    assert farms.matched is True
    assert farms.reason == 'strong_positive'

    trades = match_post(
        'Maçonnerie, couverture, plomberie, électricité…',
        alt_text='Huit entreprises s’unissent en coopérative',
    )
    assert trades.matched is True
    assert trades.reason == 'strong_positive'

    inference = match_post(
        'Could universities join the co-op on their own terms? '
        'https://git.inference.coop/co-op/support/issues/32'
    )
    assert inference.matched is True
    assert inference.reason == 'entity_in_scope:inference_cooperative'

    bare = match_post('Could universities join the co-op on their own terms?')
    assert bare.matched is False

    purchase = match_post('Council authorized a cooperative purchase agreement with Motorola.')
    assert purchase.matched is False

    heist = match_post('French cooperative bank Crédit Mutuel Arkéa was targeted in a cyberattack.')
    assert heist.matched is False

    cooperative_adj = match_post("You've been very cooperative.")
    assert cooperative_adj.matched is False


def test_cooperative_forms_missed_on_2026_11_09() -> None:
    movement = match_post(
        'I had no idea that the White Poppy movement came about in 1933... '
        'www.co-operativeheritage.coop/Blog/the-co-operative-association'
    )
    assert movement.matched is True
    assert movement.reason == 'strong_positive'

    movement_alt = match_post(
        'A note on remembrance.',
        alt_text=(
            'The Co-op Movement and the White Poppy. '
            'The Co-operative Association with the White Poppy.'
        ),
    )
    assert movement_alt.matched is True
    assert movement_alt.reason == 'strong_positive'

    newsroom = match_post(
        'Start.coop is running an accelerator for worker-led and cooperative newsrooms. '
        'The cooperative model can serve readers better than media owned by billionaires.'
    )
    assert newsroom.matched is True
    assert newsroom.reason == 'strong_positive'

    bookshop = match_post(
        'NUMAX a reçu un prix.',
        alt_text=(
            'Cette coopérative galicienne, qui partage ses locaux avec une salle de cinéma, '
            'ne dispose que de 45 m² consacrés à la vente de livres.'
        ),
    )
    assert bookshop.matched is True
    assert bookshop.reason == 'strong_positive'

    dairies = match_post(
        'California Dairies is a co-op of about 300 dairies. The owners milk cows.'
    )
    assert dairies.matched is True
    assert dairies.reason == 'strong_positive'

    seniors = match_post(
        'Elle a opté pour l’indépendance.',
        alt_text=(
            "Aurora, 73 ans, résidente d'une coopérative pour seniors : "
            'ici, ce n’est pas une maison de retraite.'
        ),
    )
    assert seniors.matched is True
    assert seniors.reason == 'strong_positive'

    communities = match_post(
        'La Regione investe sui borghi.',
        alt_text='360mila euro per sostenere le cooperative di comunità nei borghi montani.',
    )
    assert communities.matched is True
    assert communities.reason == 'strong_positive'

    cave = match_post(
        'Le Chai des Vignerons, la cave coopérative de Lézignan-Corbières, '
        'enregistre enfin une récolte normale.'
    )
    assert cave.matched is True
    assert cave.reason == 'strong_positive'

    member = match_post(
        'OSHA threatened me at the co-op I pay to be a member of. '
        "I'm not an employee and there is no boss."
    )
    assert member.matched is True
    assert member.reason == 'strong_positive'

    pledge = match_post(
        'The owner of Bloomin’ Farm Cooperative is asking 7,000 people to pledge $500 '
        'each so the community will form a cooperative and keep the land.'
    )
    assert pledge.matched is False

    supermarket = match_post('The local Co-op put the chicken breast in a security box.')
    assert supermarket.matched is False

    heist = match_post('French cooperative bank Crédit Mutuel Arkéa was targeted in a cyberattack.')
    assert heist.matched is False


def test_cooperative_forms_missed_on_2026_11_10() -> None:
    dairy = match_post(
        'The store-brand butter comes from Foremost Farms, a Wisconsin co-op '
        'owned by hundreds of dairy farms across seven states.'
    )
    assert dairy.matched is True
    assert dairy.reason == 'strong_positive'

    apex = match_post(
        'Join Co-operatives UK online to find out more about co-ops, the benefits '
        'they offer and how to get a co-op business off the ground.'
    )
    assert apex.matched is True
    assert apex.reason == 'strong_positive'

    wholesale = match_post(
        "1953 advert for the Co-op's Progress washing machine manufactured at the "
        'CWS Keighley Ironworks.'
    )
    assert wholesale.matched is True
    assert wholesale.reason == 'strong_positive'

    bookshop = match_post(
        'Lecture musicale au sein de notre librairie coopérative, pour les 50 ans de la librairie.'
    )
    assert bookshop.matched is True
    assert bookshop.reason == 'strong_positive'

    members = match_post(
        "They're now full voting members of the cooperative and will help shape Northsky."
    )
    assert members.matched is True
    assert members.reason == 'strong_positive'

    farms = match_post(
        'Black farmers open a grocery store.',
        alt_text=(
            'Fountain Heights Farms Cooperative opens a grocery store in Birmingham '
            'after nearly 70 years of food scarcity.'
        ),
    )
    assert farms.matched is True
    assert farms.reason == 'strong_positive'

    scop = match_post(
        'Les salarié·es de Scop-Ti, près de Marseille, autogèrent leur usine de thé depuis 2014.'
    )
    assert scop.matched is True
    assert scop.reason == 'strong_positive'

    jobs = match_post(
        'The founders of ChiFresh Kitchen built a network of co-ops to provide jobs and homes.'
    )
    assert jobs.matched is True
    assert jobs.reason == 'strong_positive'

    school = match_post(
        'Jean Pham, a worker-owner of Underpainting Collective, a cooperative school of fine art.'
    )
    assert school.matched is True
    assert school.reason == 'strong_positive'

    platforms = match_post(
        'Why Don’t Artists Join Together in Co-Op Platforms? '
        'Most of the money in the creative economy goes to corporations and intermediaries.'
    )
    assert platforms.matched is True
    assert platforms.reason == 'strong_positive'

    hoax = match_post(
        'Apple Corps is going to do Imagine Multimedia. There was a vote after '
        "Paul and Ringo's apparent deaths.",
        alt_text=(
            'Why Don’t Artists Join Together in Co-Op Platforms? '
            'Most of the money in the creative economy goes to corporations.'
        ),
    )
    assert hoax.matched is False
    assert hoax.reason == 'hard_negative'

    house = match_post(
        'Building cooperative: This will be a house that suits everyone. '
        'https://www.zeit.de/geld/2026-11/baugemeinschaft-hausbau'
    )
    assert house.matched is True
    assert house.reason == 'strong_positive'

    cleaning = match_post(
        'Green, toxin-free cleaning from a Pioneer Valley co-op that pays fair wages.'
    )
    assert cleaning.matched is True
    assert cleaning.reason == 'strong_positive'

    solar = match_post(
        'A free Sanibel solar co-op is offering education, evaluations, and '
        'bulk-purchase savings for residents who want backup power.'
    )
    assert solar.matched is True
    assert solar.reason == 'strong_positive'

    community = match_post('Homeless by GSA: The housing association bankrupting a community co-op')
    assert community.matched is True
    assert community.reason == 'strong_positive'

    shares = match_post('Buy shares in our solar co-op. The offer closes Friday.')
    assert shares.matched is False

    kickstarter = match_post(
        "We're a worker-cooperative founded by veteran gamedevs on socialist principles, "
        "and we're launching on Kickstarter next Tuesday."
    )
    assert kickstarter.matched is False

    benefit = match_post(
        'We’ll be playing some new songs at this benefit for our children’s place, '
        'a co-op preschool in Burbank.'
    )
    assert benefit.matched is False

    pledge = match_post(
        'Sun Prairie farm owner seeks 7,000 pledges to turn farm into full cooperative.'
    )
    assert pledge.matched is False

    merger = match_post(
        'The CMA has approved plans for Southern Co-op and The Co-operative Group to join forces.'
    )
    assert merger.matched is False


def test_cooperative_forms_missed_on_2026_11_11() -> None:
    cases = [
        'Discover how a member-owned co-op built the Seattle REI flagship.',
        'The co-op has no ad inventory to fill: member dues fund the service.',
        'Bison dip is made by a co-op. Upstate Niagara is owned by about 230 family dairy farms.',
        'Brighton and Hove Energy Services Co-op is opening a solar communities programme.',
        'Berkshire Co-op operating in the red for third year, finances in dire straits.',
        'Learn how we can help your co-op build a stronger financial foundation.',
        'lmao wait wft ace hardware is a co-op???',
        'We are now accepting bookings for the West Village Rehearsal Co-Op (WVRC).',
        'A Sabby co-op member with a monthly subscription should update payment.',
        'Wisconsin Food Hub Cooperative is bringing locally grown produce into school cafeterias.',
        'The county distributed tools to 50 Savings and Credit Cooperative Societies.',
        'Organic Valley operates as a farmer-owned cooperative rather than a corporation.',
        'Voxeurop is the first publication managed by a European press cooperative.',
        'VGS is a publishing cooperative managed by a voluntary board of directors.',
        'Adieux au patronat: gestion ouvrière dans une usine reprise en coopérative.',
        'Frédéric Mauduit, nouveau président de la coopérative Sherpa.',
        'If we have private equity should we not have cooperative equity?',
        'Jersey Homesteads was a cooperative community planned for garment workers.',
        'ICA helps bring cooperative practice closer together.',
        "C'est une coopérative qui réfléchit, investit, et innove.",
        'La coopérative a racheté une station service dont le propriétaire partait.',
        'Can a cooperative model help university spin-outs scale?',
        'Début de chantier pour la coopérative d’habitation La Solidarité.',
        'My new local pub is a gem. It is a cooperative, and the beer is local.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    emilia = match_post(
        '',
        alt_text=(
            "Cooperative, un valore aggiunto per l'Emilia-Romagna. "
            "I risultati dell'indagine dell'Osservatorio regionale sulla Cooperazione."
        ),
    )
    assert emilia.matched is True
    assert emilia.reason == 'strong_positive'

    party = match_post('Friendsgiving dinner at the West Village Rehearsal Co-Op from 5 to 8.')
    assert party.matched is False

    renters = match_post(
        'Workers get first dibs to turn it into a cooperative, and generous grants '
        'from the state. Euthanise the renters already.'
    )
    assert renters.matched is False

    extension = match_post(
        'As a Master Gardener with Cooperative Extension, I am appalled that the '
        'county removed Extension funding.'
    )
    assert extension.matched is False

    tools = match_post(
        'What would it take for newcomers to actually join and use cooperative tools online?'
    )
    assert tools.matched is False

    electric = match_post('The rural electric co-op is raising the kilowatt rate this winter.')
    assert electric.matched is False

    hockey = match_post('The school board will seek legal advice on a boys hockey co-op.')
    assert hockey.matched is False

    dues_only = match_post('Reminder: member dues for the chess club are due Friday.')
    assert dues_only.matched is False


def test_cooperative_forms_missed_on_2026_11_12() -> None:
    cases = [
        'Four reporters started a co-op after their papers closed.',
        "That's how the Co-op started. Pooling saved money, then they opened a storefront.",
        'I am glad to see a co-op emerging around the ATmosphere.',
        'They are going to build Assembly as a co-op.',
        'Software to start and run a co-op or other democratic workplace.',
        'Governance software forged in co-op principles.',
        'Introducing the Atmosphere Community Cooperative, governed by its members.',
        'Edinburgh Community Solar Co-operative owns and operates the panels.',
        'Lock in your co-op shifts early or you will be sorting potatoes.',
        'Who we are: a member-governed home. Atmosphere Co-op.',
        "L'Alliance coopérative internationale ouvre PortailCoop.",
        "La coopérative foncière eclOOre mobilise l'épargne citoyenne.",
        'French cooperative law solved this with the titre participatif.',
        'A cooperative software initiative that helps shops collectively own their booking tools.',
        'Jersey Homesteads was planned as a cooperative community for garment workers.',
        'Come to the workshop, and join our co-op.',
        'Honoured to support as the cooperative gets set up.',
        'Really Really Free Market: Clothing Swap 11/15',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text

    drops = [
        'Luma Island adds four-player cross-platform co-op on December 2.',
        'I started a co-op game server for the weekend.',
        'The co-op shifts to a new map after the boss.',
        'Join our co-op game tonight.',
        (
            'The zoning code cannot be changed to support the Community Land Trust, '
            'which I support, unless staff support the changes, which I do not support #a2council'
        ),
        'Atmosphere Community Cooperative has been verified by @bsky.app.',
        'The really really free market archive needs a new index.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text

    platform = match_post('Our platform co-op shares surplus with the workers who build it.')
    assert platform.matched is True
    assert platform.reason == 'strong_positive'


def test_cooperative_forms_missed_on_2026_11_13() -> None:
    cases = [
        'The Really Really Free Market is one of my favorite things in LA.',
        'Some scenes from the Really Really Free Market.',
        "The Finland Co-op, Minnesota's oldest continuing co-op since 1913.",
        'Surrey ACORN holds a Save Our Co-op, Save Our Homes Day of Action.',
        'As a multi-stakeholder co-operative, the writers are paid by subscribers.',
        'The app is owned by the taxi drivers.',
        'Its fishermen still run their own co-op, as they have since 1948.',
        'I want to make the social platform a customer-owned co-op.',
        'Our co-op windfarm has been spinning idle for most of the month.',
        'The Cooperative Wholesale Society office and warehouse in Manchester.',
        'I organized eight families into a loose co-op at the farmers market.',
        'If people want a non-profit grocery, they can form a co-op.',
        'A new platform to build knowledge for a stronger cooperative movement.',
        'The cooperative village of Hjortshøj has been a living laboratory since 1992.',
        'Wakefern celebrated its cooperative roots at the annual meeting.',
        'The World Cooperative Monitor tracks the largest cooperatives.',
        'The Cambridge Artists Cooperative crafts a shop of member works.',
        'Subscribe to our journalist-owned cooperative.',
        'The credit cooperative society pools savings for cheap loans.',
        'De-Google Together is hosted by Bunk Computer Cooperative.',
        'Il festival è promosso da Confcooperative.',
        'Le quatrième lieu de vie de la coopérative ouvre ses portes.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text

    drops = [
        'Edinburgh Community Solar Co-operative launches new share offer.',
        (
            'A clear bipartisan win is massive building reform. '
            'And they even brought up community land trusts!'
        ),
        'Pico Park is a platform co-op puzzle game for two to eight players.',
        (
            'Every Walmart will be a trans-run co-op and the Walton family '
            'will be flensed for winter heating.'
        ),
        'The community land trust holds the land so occupancy is not a landlord title.',
    ]
    results = [match_post(text) for text in drops]
    assert results[0].matched is False
    assert results[1].matched is False
    assert results[2].matched is False
    assert results[3].matched is False
    assert results[4].matched is True
    assert results[4].reason == 'strong_positive'


def test_cooperative_forms_missed_on_2026_11_14() -> None:
    cases = [
        'Bring them to be repaired at Karma Co-op. RepairCafe Toronto is co-hosting.',
        'A poster for the Alexandria Clay Co-op pottery sale.',
        'Co-op City Times: November 18 Open Board Meeting Agenda.',
        'A Barcelona cooperative offers a non-profit, right-to-use model for long-term homes.',
        'This film is about their felt shoe and textile cooperative in Kyrgyzstan.',
        'City council is weighing a statue against our community college childcare cooperative.',
        'La centrale a été développée avec la coopérative citoyenne BretiSun.',
        'Equal Exchange is a cooperative specialising in coffee grown by women.',
        'Civil Law indivisible reserves lock cooperative equity in the common fund.',
        (
            'The colony aimed at a self-sustaining life through '
            'cooperative farming and light industry.'
        ),
        "La chaîne d'épiceries passe du statut de coopérative à celui de SRL.",
        'Cooperative member fees cover the cold storage so stores can buy food near wholesale.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive'

    drops = [
        'The sewing team at the repair cafe fixed a coat.',
        'His pitch was a cooperative farming community. The tract became a summer resort.',
        'The right to use this software is included with the license.',
        'Central Virginia Electric Cooperative cut the ribbon on a solar facility.',
        'Cooperative Bank of Kenya raised its interim dividend.',
        'Our co-op escape room game arrives on Steam in two days.',
        'We’ll be playing songs at a benefit for a co-op preschool in Burbank.',
        'Thanks to our co-op student, the toy section is restocked.',
        'Has cooperative federalism become permissive federalism?',
        'Pico Park is a platform co-op puzzle game for two to eight players.',
        'Edinburgh Community Solar Co-operative launches new share offer.',
        'A shooting in Co-op City left two people injured.',
        'Spain’s cooperative answer to the housing crisis.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_15() -> None:
    cases = [
        'The directory internet, rebuilt as a co-op. 0% platform fees. No ads. No VC.',
        (
            'We created a "co-op within a co-op" and let young people build it. '
            'One called it a community business, not one where it is every person '
            'for themselves.'
        ),
        'Tillamook is suing the co-op that owns Darigold to keep a milk pooling agreement alive.',
        'Maryland & Virginia Milk Producers, a co-op since 1920: 750 member farms.',
        "Helena's club burned, then rose again. Now a public co-op, its Rathskeller is open.",
        "Land O'Lakes is an American agricultural cooperative known for its butter.",
        "Monet fundó la Société Anonyme Coopérative d'Artistes-Peintres en 1873.",
        '282 doctors founded a cooperative in Adana and press their own olive oil.',
        'Se domattina le cooperative sociali andassero in black out, il paese si ferma.',
        'Welfare, Gardini: "Paese si ferma senza cooperative".',
        'The Cooperative Cure for Capitalism',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive'

    amesbury = match_post(
        "Remember when Amesbury's new Co-op opened?",
        alt_text=(
            'Crowds gathered to celebrate the opening of a new Co-op superstore '
            'in Amesbury, continuing a relationship stretching back to the early 20th century.'
        ),
    )
    assert amesbury.matched is True
    assert amesbury.reason == 'strong_positive'

    mobile = match_post(
        'Good Morning from the land of the Finns',
        alt_text="Customers about to enter cooperative Mäki-Matti's mobile shop 'Auto-Matti'.",
    )
    assert mobile.matched is True
    assert mobile.reason == 'strong_positive'

    preschool = match_post(
        '',
        alt_text=(
            'Parents and educators warn state funding changes threaten '
            'cooperative preschool programs.'
        ),
    )
    assert preschool.matched is True
    assert preschool.reason == 'strong_positive'

    darigold = match_post(
        'Tillamook is suing over a terminated agreement.',
        alt_text='The lawsuit is against the dairy cooperative that owns Darigold.',
    )
    assert darigold.matched is True
    assert darigold.reason == 'strong_positive'

    drops = [
        "I haven't played a co-op since last year.",
        'Muse at Co-op Live in Manchester was a laser-soaked masterclass.',
        'Please join me in supporting co-op! coopradio.org/donate/',
        'A woman in my co-op brought pillows to the Board Meeting.',
        'The soul veg popup at the co-op was excellent.',
        'We’ll be playing songs at a benefit for a co-op preschool in Burbank.',
        (
            'pour remettre en cause le système, passer à une propriété coopérative, '
            'collective ou publique, sortir le rail de la sphère privée.'
        ),
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Cooperative Bank of Kenya raised its interim dividend.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_16() -> None:
    cases = [
        (
            "The Calavo sticker on the avocado began as a growers' co-op in 1924. "
            'California avocado farmers copied the Sunkist model.'
        ),
        (
            'In 2005 I set up a wind turbine co-op to give a local community cheap energy. '
            'I had the land, the council and the funding.'
        ),
        (
            'Discovered her on the co-op music service. '
            'It supports a cooperative digital music platform.'
        ),
        'I am daydreaming about running a cooperative grocery store.',
        (
            'The Dr. U.S. Awasthi Initiative in Cooperative Economics '
            'funds research on cooperatives.'
        ),
        'Maybe time for them to just go ahead and start a new coffee cooperative.',
        (
            'I joined this cooperative thing to make it think the way I do, and if I fail, '
            'I hate it and leave.'
        ),
        'The district is exploring a health insurance cooperative that pools shared risk.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive'

    olive = match_post(
        'Spain’s olive oil intervention hits trouble just days after new rules take effect.',
        alt_text=(
            'A Spanish olive oil cooperative has stopped buying oil from local producers '
            'following the government’s latest intervention in the market.'
        ),
    )
    assert olive.matched is True
    assert olive.reason == 'strong_positive'

    news = match_post(
        'thesouthlander.com give us your email so you see our story tomorrow morning',
        alt_text="The Southlander The Southland's Only Investigative News Cooperative",
    )
    assert news.matched is True
    assert news.reason == 'strong_positive'

    drops = [
        'We’ll be playing songs at a benefit for a co-op preschool in Burbank.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Kit Carson Electric Co-op has maintained its base electric rates since 2016.',
        'A Dakota co-op apartment once owned by Rex Reed is listed for $5.99 million.',
        (
            'Let the very tractors weep with pride: '
            'the cabbage cooperative have coaxed a second harvest.'
        ),
        'Red billed Blue Magpies practice cooperative breeding.',
        'It is unclear whether cooperative overtures from Trump officials will survive.',
        'Tommy Douglas led the Cooperative Commonwealth Federation.',
        'Gift ideas: Palestinian Soap Cooperative olive oil soap blocks.',
        'The theft happened outside the Co-op store in Doune.',
        'A co-op restaurant management sim for 1-4 players.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_17() -> None:
    cases = [
        "Third Act volunteers can now join Clean Energy Credit Union's financial cooperative.",
        'Our little cooperative made sure to have D&O insurance before users joined our PDS.',
        'Our next Co-op Conversation is on cooperative democracy and the boardroom.',
        'Consum, the Valencian cooperative, opens a 1,135 square metre supermarket.',
        'The Irish Organic Milk Suppliers Cooperative established a dairy producer organisation.',
        'Sandrine organise un job dating pour notre coopérative MEDICOOP.',
        'In a just world, every tech company would be a leftist co-op.',
        'Chico Natural Foods Co-op’s board found its footing through a GM transition.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive'

    doula = match_post(
        'Doula care is growing in North Carolina’s rural counties.',
        alt_text='A Chatham County group supports a doula cooperative.',
    )
    assert doula.matched is True
    assert doula.reason == 'strong_positive'

    ambulance = match_post(
        'www.ctaq.com',
        alt_text=(
            'CTAQ : Coopérative des techniciens ambulanciers du Québec. '
            'La CTAQ offre un service paramédical à ses membres.'
        ),
    )
    assert ambulance.matched is True
    assert ambulance.reason == 'strong_positive'

    grain = match_post(
        'WA’s harvest is piling into the grain network.',
        alt_text='Cooperative Bulk Handling Group logged 665,000 tonnes at Kwinana.',
    )
    assert grain.matched is True
    assert grain.reason == 'strong_positive'

    forestry = match_post(
        'New episode of Forestry Now.',
        alt_text='Victor Barber from Western Forestry Co Op explains how harvesting works.',
    )
    assert forestry.matched is True
    assert forestry.reason == 'strong_positive'

    solar = match_post(
        'Coconut Creek was asked to publicize a homeowner buying group.',
        alt_text=(
            'Solar United Neighbors urged the city to publicize a free solar co-op. '
            'The nonprofit uses group purchasing and is not seeking city funding.'
        ),
    )
    assert solar.matched is True
    assert solar.reason == 'strong_positive'

    wind = match_post(
        'Minstens de helft van de windmolens blijft in handen van de buurt.',
        alt_text=(
            'De Windvogel is samen met drie Utrechtse energiecoöperaties '
            'het lokaal eigendom aan het organiseren.'
        ),
    )
    assert wind.matched is True
    assert wind.reason == 'strong_positive'

    films = match_post(
        'GRIEF screens November 18 at the Filmmakers Co-op in NYC.',
        alt_text='A filmmaker-member of the co-op curated the program.',
    )
    assert films.matched is True
    assert films.reason == 'strong_positive'

    drops = [
        'Give monthly to Drivers Cooperative Colorado and the match is 100%.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Co-operative Bank is cutting mortgage rates by 20 basis points.',
        'Delivery app got a mad offer on co-op veg.',
        'A $6M co-op in the Dakota was Rex Reed’s longtime home.',
        'Helldivers 2 co-op with the squad this weekend.',
        'Red billed Blue Magpies practice cooperative breeding.',
        '2027 Summer Co op Manufacturing Technology, Swiftwater PA.',
        'The board renewed a unified bowling co-op with the Catholic school.',
        'We’ll be playing songs at a benefit for a co-op preschool in Burbank.',
        'The solar co-op published a share offer for new members.',
        'Mohave Electric Cooperative congratulates its Citizen of the Year.',
        'Two officers were shot at Co-op City in the Bronx.',
        'Our little cooperative game night is on Thursday.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_18() -> None:
    cases = [
        (
            'En France, le solaire citoyen et solidaire avec la coopérative SolarCoop. '
            'Kits et wébinaires.'
        ),
        ('Black farmers in a cooperative in Alabama opened a grocery store in Fountain Heights.'),
        'Fram Farmers, a cooperative owned by its farmers, won a new cooperative award.',
        'Forming a Publishing Co-op: The Ups & Downs.',
        "New Zealand's fertiliser co-ops manage risk for farmers who own them.",
        'Our developer co-op has been building MVPs and mobile apps for startups.',
        'In favour of credit unions & other cooperative models that follow the law.',
        'Robert Owen founded the cooperative community at New Harmony, Indiana.',
        'The Bridge of Blessing Farmers Agriculture Cooperative received a livelihood grant.',
        'At Multipharma, our cooperative model gives a clear answer: the people who count on us.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    podcast = match_post(
        'What do Ungagged do? Have a look.',
        alt_text=(
            'Descriptive text about the not-for-profit cooperative podcast and article platform.'
        ),
    )
    assert podcast.matched is True
    assert podcast.reason == 'strong_positive'

    solar_card = match_post(
        'Un petit coup de projecteur.',
        alt_text='Société coopérative photovoltaïque. Commandez vos panneaux solaires.',
    )
    assert solar_card.matched is True
    assert solar_card.reason == 'strong_positive'

    kickstarter = match_post(
        'Full trailer for Delta x Dungeon Breaker by Timeless Way Interactive: '
        'an equal ownership worker cooperative #kickstarter #gametrailer'
    )
    assert kickstarter.matched is False
    assert kickstarter.reason == 'hard_negative'

    housing = match_post(
        'Laurie Fitz invites residents to share what it is really like '
        'transitioning into cooperative housing.'
    )
    assert housing.matched is False

    drops = [
        '2027 Summer Co-op Manufacturing Science, Framingham, MA.',
        'Engineering co-op prep for next semester.',
        'Il est toujours possible de prendre des parts de la coopérative.',
        'Kick off the year-end fundraising campaign for our members.',
        "Ranger's Path leaves Early Access with two-player co-op.",
        'Two officers were shot at Co-op City in the Bronx.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_19() -> None:
    cases = [
        (
            'Does selling mean I am an owner? The article is about selling on '
            'Artisans Cooperative and becoming a member-owner.'
        ),
        ('The Sacramento-based almond cooperative will reopen membership after a 10-year closure.'),
        (
            'Ocean Spray is a cooperative of farm business owners, which has '
            'very little to do with treatment of farm workers.'
        ),
        ('A conversation on the work of Nundah Community Enterprises Cooperative.'),
        (
            'La coopérative L’Arban accompagne particuliers et collectivités '
            'dans l’éco-rénovation de logements.'
        ),
        'The coffee shop is a co-op now, and everyone is growing their own food.',
        "It's a co op site, not like bandcamp, which venture capital keeps passing around.",
        (
            'Timeless Way Interactive is organized as a worker owned gamedev '
            'cooperative developing Delta x Dungeon Breaker.'
        ),
        (
            'Group Health Cooperative member Joe Gardiner received a new heart, '
            'and Group Health pays the cost.'
        ),
        (
            'The Technology Freedom Cooperative is a project to break up with Big Tech '
            'and share an archive server.'
        ),
        ('Join the webinar on cooperative banking experiences from India, Malaysia and Australia.'),
        'Parkdale’s Danu Social House became a co-op, a neighbourhood third space.',
        'From a £9m grocery to a 1,400-farmer co-op.',
        'Seven residents signed up after joining a solar co-op workshop.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    writer = match_post(
        'Olivia Charles on music and finally living as herself.',
        alt_text='Olivia Charles: The Flaming Hydra Interview a fiery writer-owned cooperative',
    )
    assert writer.matched is True
    assert writer.reason == 'strong_positive'

    nundah_alt = match_post(
        'Really enjoyed this conversation with Dr Peter Westoby.',
        alt_text='Richard Warner, Co-ordinator of Nundah Community Enterprise Co-op',
    )
    assert nundah_alt.matched is True
    assert nundah_alt.reason == 'strong_positive'

    artist = match_post(
        'Wednesday advert of the week.',
        alt_text='Aberdeen City Arts Board artist co-op. Original designs.',
    )
    assert artist.matched is True
    assert artist.reason == 'strong_positive'

    drops = [
        'French cooperative bank Crédit Mutuel Arkéa was targeted in a cyberattack.',
        (
            'Help keep Drivers Cooperative Colorado rolling: new monthly gifts '
            'are matched 100%, up to $100.'
        ),
        'Former Co-op building to become a fitness studio and ironing business.',
        'Midwest Electric is returning $2.5 million to members who had electric service.',
        'Central Electric Cooperative is accepting applications for its youth trip.',
        'White-fronted nun-birds are cooperative-breeding pairs plus helpers.',
        (
            'It is a Mitchell-Lama co-op, where the city controls the price and '
            'owners cannot resell at a profit.'
        ),
        'An introduction with EmpowerLocal and the Center for Cooperative Media.',
        "Ranger's Path leaves Early Access with two-player co-op.",
        "You've been very cooperative.",
        'Hegseth arrived to sign a cooperative defense agreement.',
        "Iowa's largest farm cooperative is suing its former CEO.",
        'Thank you Tillamook cooperative.',
        'We work in a cooperative manner wherein 51% of profit goes to upgrades.',
        'Shein attiva in Italia il programma Cooperative Logistics.',
        'Full trailer for an equal ownership worker cooperative #kickstarter',
        'The worker owned electric cooperative posted a new rate notice.',
        'I manage a co-op owned & operated by leftists. We want to donate to campaigns.',
        'Support us through the Co-op Local Community Fund on the Co-op app.',
        'Golding Homes completes a stock transfer from a housing co-op.',
        'Night of the Living Toys lets you stuff your co-op partners into boxes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_20() -> None:
    cases = [
        'Hensall seems small on the map, its farmer owned co-op exports dry beans.',
        "Artisans who are anti AI should consider trying Artisan's Cooperative!",
        'Premi per Incontro, cooperativa di comunità, e Almaflores.',
        'A weeklong conference for worker-owned newsrooms just wrapped up.',
        "Bonnington Square's squatters' cooperative preserved terraced homes.",
        'Nürnberg explores a fan cooperative to fund stadium redevelopment.',
        'FC Nürnberg is considering a supporter cooperative for the stadium.',
        (
            'In a cooperative business, there is no distance between the CEO '
            'and the farmers who own the company.'
        ),
        'Free art at City Art Cooperative Gallery runs through November 27.',
        'We collectively buy a few GPUs and rotate them through the co-op.',
        'Hippie fans put together a co-op to open a juice bar club.',
        'Beyond The Music is the co-operative global music and media conference.',
        'Intrigued by this cooperative filmfestival of collaboratively made works.',
        'Wonder what a co-op platform would look like for workers locked out of processors.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    fontstand = match_post(
        'More cooperatives, today for type foundries.',
        alt_text='Pssst, the Fontstand Cooperative now exists',
    )
    assert fontstand.matched is True
    assert fontstand.reason == 'strong_positive'

    leaders = match_post(
        'I wrote an essay about why collective action is how we survive.',
        alt_text=(
            'Grounded Together: Why Cooperative Organizing Works When Systems Fail. '
            'The groundstop stranded worker-owned media leaders.'
        ),
    )
    assert leaders.matched is True
    assert leaders.reason == 'strong_positive'

    principles = match_post(
        '',
        alt_text=(
            'Co-Operative Principles Are The Foundation Of Development at the Sahakari awards.'
        ),
    )
    assert principles.matched is True
    assert principles.reason == 'strong_positive'

    started = match_post(
        'One idea sparked by the layoff wave.',
        alt_text='Someone who wants to start a #cooperative instead of another corporation.',
    )
    assert started.matched is True
    assert started.reason == 'strong_positive'

    media = match_post(
        'A report on media run on #cooperative principles is coming out.',
        alt_text=(
            'Learning from cooperatives: media organizations inspired by cooperative principles.'
        ),
    )
    assert media.matched is True
    assert media.reason == 'strong_positive'

    drops = [
        'It is a Mitchell-Lama co-op, where the city controls the price.',
        'Starting a co-op discord server for streamers to promote themselves.',
        "Let's start a cooperative game tonight.",
        'The board game teaches cooperative principles of play.',
        'Support us through the Co-op Local Community Fund on the Co-op app.',
        'Central Electric Cooperative is accepting applications for its youth trip.',
        'Thank you Tillamook cooperative.',
        'A fan cooperative board game night at the library.',
        'Fans put together a co-op game for the poster.',
        'Wonder what a co-op platform game would look like.',
        'Couch co-op pixel platformer for two cats.',
        'White-fronted nun-birds are cooperative-breeding pairs plus helpers.',
        'Full trailer for an equal ownership worker cooperative #kickstarter',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_21() -> None:
    cases = [
        (
            'Magnum Photos is a cooperative of acclaimed, independent photographers '
            'who document daily life.'
        ),
        ('The Brick House is a cooperative of writers, artists, and editors founded in 2020.'),
        'VatN plays at The Monarch, a cooperative musician workerspace in Louisville.',
        ('Rabobank is a cooperative bank established by farmers in the late nineteenth century.'),
        'Windcoop est une coopérative maritime basée à Lorient.',
        'Le moyen, rejoindre la coopérative d’activité et d’emploi coop alpha.',
        (
            'A renewable energy cooperative is bringing pathways for trading work '
            'to Chicago’s south side.'
        ),
        'He has been living at the farm the Longo maï collective took over.',
        'Leading Austrian wine producer and cooperative Domäne Wachau unveiled the vintage.',
        'She has been leading the cranberry growers’ cooperative for a few months.',
        'Not a member? Join the co-op at subvert.fm',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    sighting = match_post('I saw Gaby Hoffmann checking out at the Park Slope Food Coop')
    assert sighting.matched is False
    assert sighting.reason == 'hard_negative'

    stocking = match_post('i stocked nut butters at the park slope food co-op with peter sarsgaard')
    assert stocking.matched is True
    assert stocking.reason == 'strong_positive'

    meeting = match_post('I saw the food co-op board post the meeting notes.')
    assert meeting.matched is True
    assert meeting.reason == 'strong_positive'

    drops = [
        'Cooperative Bank of Kenya raised its interim dividend.',
        'Pedernales Electric Cooperative approved a 5% rate reduction.',
        'Spirit Island is a cooperative strategy game where island spirits drive off invaders.',
        'Double your gift to Drivers Cooperative Colorado through December 8.',
        'La coopérative lance une levée de fonds citoyenne pour son modèle agroécologique.',
        'One challenge of living in co-op housing is individual preference.',
        'Join the co-op at discord.gg for the raid night.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_22() -> None:
    cases = [
        (
            'I subscribe to a fishing boat cooperative and every week I pick up a slab of fish '
            "from a cooler on someone's porch."
        ),
        (
            "A fire tore through the workspace of the FAMIOVA Women's Weaving Cooperative, "
            'leaving the women without their source of livelihood.'
        ),
        (
            'Bavaria’s biggest wine producer asks 1,100 growers to delay grape payments.',
            'The Franconian cooperative says deferring harvest proceeds is necessary.',
        ),
        'Italy’s League proposed a 12-month loan moratorium for wine cooperatives.',
        "We will have whistle kits at tomorrow's Really (Really!) Free Market!",
        'Really Really Free Market this Saturday in the park.',
    ]
    for item in cases:
        text, alt = item if isinstance(item, tuple) else (item, '')
        result = match_post(text, alt_text=alt)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    community = match_post('The community cooperative runs the town grocery.')
    assert community.matched is True
    assert community.reason == 'strong_positive'

    ad = match_post(
        'It’s McDonald Carpet One’s 50th Anniversary, and they are this week’s member feature! '
        'Come visit them today and discover the distinctive blend of a local business and '
        'community cooperative.'
    )
    assert ad.matched is False
    assert ad.reason == 'hard_negative'

    drops = [
        'The really really free market archive needs a new index.',
        'Like REALLY REALLY nicely? Like REALLY REALLY REALLY nicely?',
        'Cardedeu Opens Catalonia’s Largest Private-Land Housing Co-op.',
        'Play Viticulture as a cooperative game with the Viticulture World expansion.',
        'Help keep the co-op accessible. Donate via www.gofundme.com/f/support-the-coop.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_23() -> None:
    cases = [
        (
            "Mon plan économique de philosophe : fin de l'économie de propriété lucrative "
            'et économie à 0%. Toute entreprise devient coopérative à but non lucratif. '
            'Financement par prêt bancaire à 0%. Zéro dividende. '
            'Tous les produits à prix coûtant.'
        ),
        (
            'Raga has a new cooperative grain warehouse. Storage can buy time, but it is '
            'not a buyer. Intake rules, fees and who buys the grain will determine how '
            'useful it is.'
        ),
        (
            'Sicilian cooperatives seek €50 million to rescue the island’s wine sector '
            '#WineCooperatives'
        ),
        (
            "We're offering free cups of coffee to show our gratitude for our cooperative "
            'community. Visit the café through Wednesday.'
        ),
        (
            'Afro-Colombian women use territorio colectivo and comadreo to build '
            'cooperative economic futures against racial capitalism.'
        ),
        (
            'Fund a cooperative publishing company that eschews generative models and '
            'publishes writers trad pub will not.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    drops = [
        'Toute entreprise devient coopérative.',
        'Create a cooperative community for women who are aging alone.',
        'Our cooperative community of players finished the campaign.',
        'Sicilian cooperatives seek €50 million to rescue the island’s wine sector.',
        'The retail sale is advertised à prix coûtant this weekend.',
        'Play Viticulture as a cooperative game with the Viticulture World expansion.',
        'Cardedeu Opens Catalonia’s Largest Private-Land Housing Co-op.',
        'Check out the cooperative publishing company on Kickstarter.',
        'The cooperative publishing game ships a new board.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_24() -> None:
    cases = [
        (
            'Target and Home Depot, and it’s made my life immeasurably better because '
            'I’ve discovered as a result that locally owned stores in the Ace Hardware '
            'cooperative have literally anything I’d want from either of those.'
        ),
        (
            'Country Gate Players Workshop Cooperative presents Cratchit, an original '
            'family holiday musical.'
        ),
        (
            'La Coop de Rogersville peine à retrouver l’équilibre financier',
            'La Coopérative de Rogersville, située à Nouvelle-Arcadie, subit toujours '
            'les répercussions de la perte de son contrat d’agence.',
        ),
        (
            'Who do you use for banking for your coop? I just tried to open an account '
            'and the banker had no idea how to classify a cooperative inc'
        ),
        (
            'www.shelf-awareness.com/theshelf/202',
            'Vayinafash Press, a publishing imprint and marketing cooperative for '
            'independent Jewish authors, has launched with a list of 11 books',
        ),
        (
            'TIL...',
            'gönghé, which is an abbreviation for "industrial cooperative"? '
            'Like it was just a term for a worker-run organization?',
        ),
        (
            '',
            'Bridget Swift | General Mgr, West Michigan Processing Co-op',
        ),
        'La coopérative de production a ouvert son magasin.',
    ]
    for item in cases:
        text, alt = item if isinstance(item, tuple) else (item, '')
        result = match_post(text, alt_text=alt)
        assert result.matched is True, text or alt
        assert result.reason == 'strong_positive', text or alt

    drops = [
        'Ace Hardware has a sale on drills this weekend.',
        'Play the workshop cooperative game tonight.',
        'The processing co-op mode is online only.',
        'La coopérative de jeux sort un nouveau titre.',
        'La coopérative de crédit verse un dividende.',
        'La coopérative de logement ouvre ses inscriptions.',
        'Do you want the heritage ethically slaughtered kosher turkey cooperative story?',
        'Support the cooperative where I write essays about the train.',
        'Cooperative Bank of Kenya raised its interim dividend.',
        'Pedernales Electric Cooperative approved a 5% rate reduction.',
        'Check out the journalist-owned cooperative on Kickstarter.',
        'Red billed Blue Magpies practice cooperative breeding.',
        'Cardedeu Opens Catalonia’s Largest Private-Land Housing Co-op.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_25() -> None:
    cases = [
        (
            'Fountain Heights in Birmingham went nearly 70 years without a grocery store. '
            'So a neighborhood farm co-op built one.'
        ),
        'La Coopérative radiophonique de Toronto recrute jusqu’à 3 membres pour son CA.',
        (
            'All my music friends should checkout the @subvert.fm cooperative. '
            'It is a magnificent place for artists to host exclusive audio.'
        ),
        'Howard Brodsky, Global Chairman, International Cooperative Alliance G20 Group.',
        (
            'Join us for a virtual town hall.',
            'Support our worker-led, community-owned cooperative news outlet.',
        ),
        (
            'La Coopérative Sodiaal et Alsace Lait entrent en négociation exclusive.',
            'Sodiaal, première coopérative laitière française, annonce l’acquisition.',
        ),
        (
            '« Nous avons racheté notre PME » : l’histoire de ces salariés devenus patrons.',
            'Le modèle de la coopérative fait ses preuves lors des transmissions d’entreprises.',
        ),
        (
            'Confluence Conseil : “La parole est libre”.',
            'Confluence Conseil, société de services numériques, s’est transformée en coopérative.',
        ),
        (
            'Just signed up for Cooperative Power with Indigo Power.',
            'Cooperative Power. We’re done with the traditional energy model. We’re non-profit.',
        ),
        'Ven a las jornadas de puertas abiertas de Mondragon Unibertsitatea.',
    ]
    for item in cases:
        text, alt = item if isinstance(item, tuple) else (item, '')
        result = match_post(text, alt_text=alt)
        assert result.matched is True, text or alt
        assert result.reason == 'strong_positive', text or alt

    pledge = match_post(
        'Daniel Mondragon drives with COOP to make a difference in his community. '
        "Help Colorado's driver-owned rideshare keep building: new monthly gifts matched "
        '100%, up to $100, through Dec. 8. https://coloradodrivers.coop/donate'
    )
    assert pledge.matched is False
    assert pledge.reason == 'hard_negative'

    surname = match_post('Daniel Mondragon drives with COOP to make a difference.')
    assert surname.matched is False

    university_drive = match_post(
        'Mondragon Unibertsitatea: new monthly gifts matched 100% through December 8.'
    )
    assert university_drive.matched is False
    assert university_drive.reason == 'hard_negative'

    drops = [
        'Dominique Schelcher (Coopérative U) tops the ranking of everyday bosses.',
        'I live in a cooperative, so building maintenance is taken care of.',
        'Lumen Cooperative is a house in a strategy game.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'La coopérative de logement ouvre ses inscriptions.',
        'Play the workshop cooperative game tonight.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_26() -> None:
    cases = [
        (
            'The Keihoku Forestry Cooperative in Ukyo ward, Kyoto, needed a materials '
            'store and garage, and built it from timber its own members had cut.'
        ),
        (
            'the largest shareholder in the ocean spray cranberry cooperative is also '
            'one of the largest producer of engineered soils in the northeast US.'
        ),
        (
            "They're a grower-owned cooperative, the farmers in the Pine Barrens "
            'are all great people.'
        ),
        "Ocean Spray is a grower's cooperative, owned by landowners, not workers.",
        'Ocean Spray is a grower’s cooperative, owned by landowners, not workers.',
        (
            'talking about the present challenges and future promise of cooperative '
            'business on Iowa Public Radio'
        ),
        (
            'a purportedly substantive debate where Ocean Spray is a benevolent '
            "worker's cooperative being oppressed by evil anti-worker foodies"
        ),
        (
            'You can support cooperative agriculture and DIY your Goo by purchasing '
            'Ocean Spray cranberries in a bag'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    drops = [
        'Play the forestry cooperative board game tonight.',
        'The cranberry cooperative game ships Friday.',
        'A grower-owned cooperative board game.',
        "Play the grower's cooperative board game.",
        'Cooperative agriculture game night is sold out.',
        'The challenges of a cooperative business agreement between two firms.',
        'non-cooperative business as usual',
        'Red billed Blue Magpies practice cooperative breeding.',
        'Pedernales Electric Cooperative approved a 5% rate reduction.',
        'Full trailer for an equal ownership worker cooperative #kickstarter',
        "Iowa's largest farm cooperative is suing its former CEO.",
        (
            'At the Consolidated Farmers Cooperative Elevator, the scale ticket '
            'is the only scripture that matters.'
        ),
        'Support us through the Co-op Local Community Fund on the Co-op app.',
        'Cardedeu Opens Catalonia’s Largest Private-Land Housing Co-op.',
        "You've been very cooperative.",
        'Do you want the heritage ethically slaughtered kosher turkey cooperative story?',
        'he is pushing for the cooperative MLS model worldwide.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_27() -> None:
    cases = [
        (
            "Happy Thanksgiving from all of us at RMEOC! This year we're grateful "
            'for co-op founders like the members of the Sand Dunes Mushroom Cooperative.'
        ),
        (
            'Our friends are looking for peer supports interested in receiving '
            'training in co-op studio development. #cooperatives #workerled'
        ),
        (
            'Free in-person bookstore comedy night in San Francisco features Bay Area '
            'comics hosted by Adobe Books & Arts Cooperative.'
        ),
        (
            'Meerkat Media Cooperative tackles challenges in community: an interview '
            'with the filmmaking cooperative behind Between Worlds.'
        ),
        (
            'How the co-op began, in the founder’s telling, and growth shaped by what '
            'members asked for. https://example.com/co-building-the-inference-cooperative/'
        ),
        'Une quinzaine d’agriculteurs cultivent des arachides pour la coopérative Océalia.',
        'Une visite dans une coopérative de santé coûte deux fois moins cher.',
        'Il en coûte 34$ en coopérative, selon la Fédération des coopératives de santé.',
        ('From Aid to Ownership: Rethinking International Development through a Cooperative Lens.'),
        ('More than 95% of GWF members approve a moratorium delaying grape payments. #Cooperative'),
        'The ocean spray cooperative calls their can of cranberry sauce the log.',
        'The Papay community cooperative runs the island shop for its members.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    artists = match_post(
        "A bundle of two of Justseeds' recent cooperative publications.",
        alt_text=(
            "SLOW COOKER is a collaborative cookbook by Justseeds Artists' Cooperative and friends."
        ),
    )
    assert artists.matched is True
    assert artists.reason == 'strong_positive'

    sante_card = match_post(
        'Deux fois moins chères en coopérative que dans le réseau public.',
        alt_text=(
            'Le coût d’une visite médicale est en moyenne deux fois moins cher '
            'dans les coopératives de santé que le réseau public.'
        ),
    )
    assert sante_card.matched is True
    assert sante_card.reason == 'strong_positive'

    drops = [
        'Play the mushroom cooperative board game tonight.',
        'One step closer to a working Co-Op build.',
        'The martial arts cooperative meets on Tuesday.',
        'A social media cooperative game mode.',
        'Play the filmmaking cooperative game.',
        "The artists' cooperative board game ships Friday.",
        'Prendre des parts pour la coopérative.',
        '23 parts sociales pour la coopérative.',
        'Investir pour la coopérative avant vendredi.',
        'Des places pour la coopérative de logement.',
        'Un scénario pour la coopérative de jeu.',
        (
            'Cheapest Diesel (B7) in the UK today: Papay community cooperative '
            'Orkney, Scotland 175.0p/L'
        ),
        'The community co-op posted unleaded at 175.0p/L.',
        'Red billed Blue Magpies practice cooperative breeding.',
        'Pedernales Electric Cooperative approved a 5% rate reduction.',
        'Cardedeu Opens Catalonia’s Largest Private-Land Housing Co-op.',
        'Full trailer for an equal ownership worker cooperative #kickstarter',
        'Il est toujours possible de prendre des parts de la coopérative.',
        'La coopérative de logement ouvre ses inscriptions.',
        "You've been very cooperative.",
        'Cooperative learning raised the math scores.',
        'More than 95% of growers approve a moratorium delaying grape payments.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_28() -> None:
    cases = [
        (
            'Contre les pressions économiques et éditoriales, des médias font '
            'le pari de la coopérative'
        ),
        (
            'Then I opened my own company and made it a cooperative nonprofit '
            'where people who work here can just do'
        ),
        'Please visit moragaartgallery, a lovely Bay Area cooperative art gallery.',
        ('Our guide to the region, the Kubsitu Cooperative, the process and how to brew it'),
        ("How a Canadian cheesemaker's cheddar recipe and a 1909 farmers' co-op built Tillamook"),
        'A 1909 farmer’s co-op built the creamery.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    drops = [
        'Le pari de la coopérative de jeu ouvre vendredi.',
        'Le pari de la coopérative de logement est complet.',
        'The cooperative nonprofit game ships Friday.',
        'A cooperative nonprofit housing lottery opened.',
        'We signed a cooperative nonprofit agreement.',
        'The cooperative art gallery board game ships Friday.',
        "Play the farmers' co-op board game tonight.",
        'The farmers co-op electric rate notice arrived.',
        (
            'Meet Sophia Avila of SLV Boss Cooperative, a worker-owned accounting '
            'co-op in the San Luis Valley. Give monthly: https://example.com/gives'
        ),
        (
            'Having a Thanksgiving Dinner Flight at Broken Clock Brewing Cooperative '
            'and the lager is tasty.'
        ),
        (
            'Unless the CC&Rs say otherwise, condominium, stock cooperative, and '
            'community apartment associations repair the common area.'
        ),
        'Delaware Electric Cooperative members remained without power Friday.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_29() -> None:
    cases = [
        (
            'Libéralisme économique sans limite ou alternative coopérative. '
            'Free trade fanaticism or cooperative alternative.'
        ),
        (
            'Dans les Yvelines, une société coopérative pour donner un avenir '
            'écologique à la plaine de Chanteloup.'
        ),
        'Please visit this lovely cooperative gallery for unique gift ideas.',
        (
            'A cooperative farming initiative near Westlock is giving newcomers '
            'the opportunity to use agricultural skills.'
        ),
        ('Lending your money to a cooperative that then lends it out at a lower rate than 25%.'),
        (
            'We have a cooperative committee meeting tonight where we discuss '
            'how the bookshop is doing. All members welcome.'
        ),
        ('La coopérative Union Champagne regroupe quinze coopératives locales et 2 300 vignerons.'),
        'CosyAI – Enabling Cooperative Ownership of AI',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    errand = match_post(
        'i also went to the bv food coop and got a bunch of organic peppers and squash'
    )
    assert errand.matched is False
    assert errand.reason == 'hard_negative'

    stocking = match_post('i stocked nut butters at the park slope food co-op')
    assert stocking.matched is True
    assert stocking.reason == 'strong_positive'

    meeting = match_post('I went to the food co-op and got the board packet for the meeting.')
    assert meeting.matched is True
    assert meeting.reason == 'strong_positive'

    drops = [
        'Une alternative coopérative au jeu sort vendredi.',
        'La société coopérative de logement ouvre les inscriptions.',
        'La société coopérative de jeu ouvre vendredi.',
        'La société coopérative de crédit a versé un dividende.',
        'The cooperative gallery board game ships Friday.',
        'The cooperative farming sim is on sale.',
        'His pitch was a cooperative farming community. The tract became a summer resort.',
        'Cooperative ownership of housing is the HOA topic.',
        'Cooperative ownership of the game stays with the studio.',
        'The interstate cooperative committee meeting set the highway budget.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_11_30() -> None:
    cases = [
        (
            'Cooperation Jackson, founded in 2014 in Mississippi’s capital to develop '
            'an economically uplifting democratic “solidarity economy,” is anchored by '
            'a network of worker-owned, self-managed cooperative enterprises.'
        ),
        (
            'PalaGalassi gremito e tanti ospiti per i 50 anni di Conserve Italia. '
            'Il colosso che associa circa 14.000 produttori attraverso decine di cooperative.'
        ),
        (
            'Nelle cooperative marchigiane Montebello e Girolomoni si sperimentano '
            'i velivoli sui cereali biologici.'
        ),
        (
            'join a credit union and insure through a mutual or cooperative. '
            'collective effort is where human achievement comes from'
        ),
        (
            'Really enjoyed the co-op radio AGM. Nice to see it is a well run '
            'union business for the members and listeners.'
        ),
        'I love my co-op radio. We own it.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    radio_card = match_post(
        'I love my co-op radio. We own it.',
        alt_text='The Coop Needs You! | Vancouver Co-op Radio CFRO 100.5FM',
    )
    assert radio_card.matched is True
    assert radio_card.reason == 'strong_positive'

    marche = match_post(
        '',
        alt_text=(
            'Nelle cooperative marchigiane Montebello e Girolomoni si sperimentano '
            'i velivoli sui cereali biologici.'
        ),
    )
    assert marche.matched is True
    assert marche.reason == 'strong_positive'

    errand = match_post(
        '[buying cinnamon at the food coop] ummm which one is festive and which one murders you?'
    )
    assert errand.matched is False
    assert errand.reason == 'hard_negative'

    stocking = match_post('i stocked nut butters at the park slope food co-op')
    assert stocking.matched is True
    buying_club = match_post('The buying club meets at the food co-op on Thursday.')
    assert buying_club.matched is True
    assert buying_club.reason == 'strong_positive'

    drops = [
        'Play the co-op radio game on Friday.',
        'The self-managed cooperative enterprise game ships Friday.',
        'Nelle cooperative marchigiane di gioco aprono venerdì.',
        'Nelle cooperative marchigiane di abitazione aprono le iscrizioni.',
        'These people need the local cooperative extension.',
        'A garage cooperative, a civilian enterprise and a private home were damaged.',
        'I like my coffee bought from a Nicaraguan co-op.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_01() -> None:
    cases = [
        (
            'How about community-owned cooperatives? The 3rd economic sector, '
            'cooperative sector, is the next viable option when the state and '
            'private sectors have not yielded necessary results.'
        ),
        (
            'An old fashion way but extremely efficient to control the power of '
            'the very rich is creating cooperatives. A cooperative to compete '
            'with Silicon Valley.'
        ),
        (
            "Fish waste to wealth: Gorrekunta women's cooperative to get State "
            'support for organic fertiliser production.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text
        assert result.reason == 'strong_positive', text

    womens_card = match_post(
        'Via: Antonie.ai #SoilHealth #Agriculture',
        alt_text=(
            "Fish waste to wealth: Gorrekunta women's cooperative to get State "
            'support for organic fertiliser production.'
        ),
    )
    assert womens_card.matched is True
    assert womens_card.reason == 'strong_positive'

    round_up = match_post(
        'At the Portland Food Co-op, members choose which Maine non-profit '
        'benefits from the Register Round-Up program. In November, it was '
        "Maine Immigrants' Rights Coalition. Read on for ways other areas in "
        'Maine are helping non-profits, from matching donations to gift cards '
        'at Hannafords.'
    )
    assert round_up.matched is False
    assert round_up.reason == 'hard_negative'

    stocking = match_post('i stocked nut butters at the park slope food co-op')
    assert stocking.matched is True
    buying_club = match_post('The buying club meets at the food co-op on Thursday.')
    assert buying_club.matched is True
    assert buying_club.reason == 'strong_positive'

    drops = [
        'The community-owned cooperative housing lottery closed Friday.',
        'The community-owned cooperative board game ships Friday.',
        'Designing the cooperative sector of the game took a year.',
        'They are creating cooperatives for housing.',
        'They are creating cooperatives for the board game.',
        "The women's cooperative housing lottery closed Friday.",
        "The women's cooperative board game ships Friday.",
        "The women's cooperative breeding study is out.",
        "The women's cooperative learning circle meets Tuesday.",
        (
            "La suppression de programmes d'énergie, déplore Solagro, "
            'une coopérative de la transition.'
        ),
        'Northeast Nebraska telephone cooperative returns capital credits.',
        'His cooperative plan is worker-owned housing. Vote NDP.',
        'Member-made tech with co-op-provided tools!',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_02() -> None:
    cases = [
        (
            'Two-hour countdown to Bruce Triggs taking over CFRO Co-Op Community '
            'Radio for an entire 24 continuous hours, celebrating the highly '
            'improbable 20th anniversary of Accordion Noir radio.'
        ),
        (
            'finally got my artist page set up on subvert.fm/okayfine\n\n'
            'happy to be a member of this co-op'
        ),
        'Happy to be a member of this co-op. The page is on subvert.fm.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    hangout = match_post(
        'Had to get up ass early to take the car in for what will hopefully be '
        'a nice cheap inspection and oil change, and am now chilling at the '
        'local worker’s co-op coffee shop, where Joan Baez just came on the radio.'
    )
    assert hangout.matched is False
    assert hangout.reason == 'hard_negative'

    coffee = match_post('The coffee shop is a co-op now, and everyone is growing their own food.')
    assert coffee.matched is True  # // pragma: allowlist secret
    assert coffee.reason == 'strong_positive'
    roasting = match_post(
        "The local worker's co-op coffee shop opened a roasting program for its members."
    )
    assert roasting.matched is True  # // pragma: allowlist secret
    assert roasting.reason == 'strong_positive'
    radio = match_post('I love my co-op radio. We own it.')
    assert radio.matched is True  # // pragma: allowlist secret
    assert radio.reason == 'strong_positive'
    joined = match_post('Not a member? Join the co-op at subvert.fm')
    assert joined.matched is True  # // pragma: allowlist secret
    assert joined.reason == 'strong_positive'

    drops = [
        'Play the co-op radio game on Friday.',
        'Play the co-op community radio game on Friday.',
        'happy to be a member of this co-op campaign on the game server',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_03() -> None:
    cases = [
        (
            'Check out the new podcast episode about how Pittsburgh Post-Gazette '
            'strikers founded a cooperative news organization, owned and '
            'democratically run by its workers and members!'
        ),
        (
            '@subvert.fm is a COOPERATIVE music platform that works like bandcamp '
            'and passes on 100% of the sale price of music to musicians.'
        ),
        'The new Issatik Co-op opened on Friday in Whale Cove, Nunavut, to applause.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    card = match_post(
        'www.cbc.ca/news/canada/...',
        alt_text=(
            'Whale Cove, Nunavut, welcomes new grocery store 2 years after the last '
            'one burned down. The new Issatik Co-op opened on Friday in Whale Cove.'
        ),
    )
    assert card.matched is True  # // pragma: allowlist secret
    assert card.reason == 'strong_positive'

    digital = match_post('Resonate is a cooperative digital music platform.')
    assert digital.matched is True  # // pragma: allowlist secret
    assert digital.reason == 'strong_positive'

    drops = [
        'The cooperative news organization game ships Friday.',
        'The cooperative music platform game ships Friday.',
        'The new engineering co-op opened fall placements.',
        'The new school co-op opened tryouts Friday.',
        'The new electric co-op opened a rate case.',
        'The new Issatik Co-op opened a new game server.',
        'Downed too many egg rolls from Seward Co-op hot bar tonight.',
        'Anyone want to do an author Co-op and buy Ingram?',
        'Play the co-op of musicians board game.',
        'The buying cooperative board game ships Friday.',
        'The resident-owned co-op game is on sale.',
        'A Park Slope one-bedroom co-op is listed for $626,000.',
        (
            'In the Novel Universe Model, participation can reveal abilities a task '
            'list misses. At a repair café, the person who greets visitors might '
            'also know how to fix the lamp.'
        ),
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_04() -> None:
    cases = [
        (
            'Pho restaurant owners formed a powerful buying cooperative to beat '
            'heavy tariffs. Group purchasing saved hundreds of shops from closing.'
        ),
        (
            'Nearly 300 residents of a Colorado mobile home park organized and bought '
            "the land under their homes. Now it's a resident-owned co-op."
        ),
        (
            'La coopérative ARTERRIS écoule l’équivalent de 4000 tonnes de blé tendre '
            'dans les 157 boulangeries et magasins affiliés à La Panetière.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    musicians = match_post(
        'bonkknobrecords.bandcamp.com',
        alt_text=(
            'Bonk Knob Records. A co-op of musicians and artists making and releasing music.'
        ),
    )
    assert musicians.matched is True  # // pragma: allowlist secret
    assert musicians.reason == 'strong_positive'

    bakery = match_post(
        'La coopérative occitane grandit.',
        alt_text='La coopérative Arterris se fait toujours plus boulangère.',
    )
    assert bakery.matched is True  # // pragma: allowlist secret
    assert bakery.reason == 'strong_positive'

    biology = match_post(
        '"Mutual Aid As A Factor Of Evolution\', Kropotkin (1902)',
        alt_text=(
            'A coyote and badger pair on a trail camera. There is a fascinating '
            'bit of biology here. Interspecies cooperation is well established '
            'between these two species.'
        ),
    )
    assert biology.matched is False
    assert biology.reason == 'hard_negative'

    gag = match_post(
        'Hey man, I know you had a rough week. Let’s go to the worker-owned co-op Hooters'
    )
    assert gag.matched is False
    assert gag.reason == 'hard_negative'

    metaphor = match_post(
        'In the Novel Universe Model, Love is participation. At a tool library, '
        'neighbors lending tools is participation. A one-week loan limit can keep '
        'a drill available to more people.'
    )
    assert metaphor.matched is False

    drops = [
        'Play the co-op of musicians board game tonight.',
        'Back the buying cooperative board game.',
        'The resident-owned co-op apartment is listed for $626,000.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_05() -> None:
    cases = [
        ("How to Design Your Co-op's Governance (a webinar by Cooperative Fund of the Northeast)"),
        (
            'Our mission is to make the right finance available, at the right '
            'time, for Cooperative enterprises in the UK.'
        ),
        (
            'Unions and cooperatives are part of one big movement. Research|Action '
            'has been working with the Union Cooperatives Council to help the '
            'cooperative world work together.'
        ),
        (
            'What we may need is a federated platform for games distribution that '
            'is governed as a worker/consumer/union-hybrid co-op.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    pledge = match_post(
        'Where your gift goes: $100 Invest in Driver Ownership. '
        'Give monthly, matched through Dec. 8. Grow as a worker-owner.'
    )
    assert pledge.matched is False
    assert pledge.reason == 'hard_negative'

    owner = match_post(
        'Jean Pham, a worker-owner of Underpainting Collective, a cooperative school of fine art.'
    )
    assert owner.matched is True  # // pragma: allowlist secret
    assert owner.reason == 'strong_positive'

    drops = [
        "The co-op's governance board game ships Friday.",
        'The cooperative enterprises game ships Friday.',
        'Play the worker/consumer co-op game tonight.',
        (
            'The country’s largest supermarket offers a plan for a competitive, '
            'cooperative enterprise.'
        ),
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_06() -> None:
    cases = [
        'A starter resource on how to form your own worker or consumer cooperative.',
        'Equity Hub: History of US Cooperative Movements.',
        (
            'She was one of the founding members of the New York all-women '
            'cooperative, A.I.R. Gallery, in 1972.'
        ),
        (
            'The punk bar Sorte René and the print cooperative Vildnis invite you '
            'to a winter market of zines.'
        ),
        'Hostsharing is a German hosting cooperative, owned by its members.',
        (
            'The Kuapa Kokoo cooperative of more than 100,000 farmers in Ghana '
            'owns 44% of the company and receives a share of profits.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    bio = match_post(
        'Du champ à la cantine : en Île-de-France, une légumerie change la donne pour le bio local',
        alt_text=(
            "À Combs-la-Ville, la Coopérative Bio d'Île-de-France transforme "
            'chaque année 800 tonnes de légumes pour la restauration collective.'
        ),
    )
    assert bio.matched is True  # // pragma: allowlist secret
    assert bio.reason == 'strong_positive'

    drops = [
        'The worker or consumer cooperative board game ships Friday.',
        'The all-women cooperative board game ships Friday.',
        'The all-women cooperative breeding study is out.',
        'The print cooperative game ships Friday.',
        'The hosting cooperative game ships Friday.',
        'The cooperative movements board game ships Friday.',
        'Play the cooperative of farmers board game.',
        'La coopérative bio jeu sort vendredi.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_07() -> None:
    cases = [
        (
            'The Brass Strap is a worker-member cooperative working to open a '
            'collectively-owned queer and lesbian bar.'
        ),
        'Danish cooperative launches ad-free social network Theta.',
        (
            'The Danish cooperative Os & Data has launched Theta, a social network '
            'designed for groups and events without advertising.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    solar = match_post(
        'Why hasn’t every big roof got solar? People powered change.',
        alt_text=(
            'Big Solar Co-op is a not-for-profit, carbon-first and people-powered '
            'organisation. We’re solarising commercial and community buildings.'
        ),
    )
    assert solar.matched is True  # // pragma: allowlist secret
    assert solar.reason == 'strong_positive'

    shift = match_post('i stocked nut butters at the park slope food co-op')
    assert shift.matched is True  # // pragma: allowlist secret
    assert shift.reason == 'strong_positive'

    workplace = match_post(
        'Then I opened my own company and made it a cooperative nonprofit '
        'where people who work here can just do the work.'
    )
    assert workplace.matched is True  # // pragma: allowlist secret
    assert workplace.reason == 'strong_positive'

    drops = [
        "Had Mongolian bbq pork from the food co-op's hot bar, and man, is my tummy happy.",
        (
            'OCLC, Inc. is a US-based nonprofit cooperative organization that provides '
            'shared technology services for its membership and the library.'
        ),
        'Do you know OCLC?',
        'The worker-member cooperative board game ships Friday.',
        'The worker-member co-op housing lottery opened.',
        'The cooperative launches an ad-free social network game.',
        'The solar co-op game is people-powered.',
        'The solar co-op share offer opened Friday.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_08() -> None:
    cases = [
        (
            'Bed-Stuy cooperative Brooklyn Supported Agriculture opened a public '
            'grocery store with sliding-scale pricing and local farmer sourcing.'
        ),
        (
            'ChungCheong Hanbang Flower Tea Cooperative is strengthening joint '
            'production and sales among its members.'
        ),
        "It's a co-op owned by its writers and it's 3 bucks a month.",
        (
            'A national co-op of about 5,000 farms bought the brand and the '
            'Franklin, Massachusetts plant in 2020.'
        ),
        ('La coopérative « Les Imaginations Fertiles » existe au Mirail, à Toulouse, depuis 2012.'),
        'Même la coopérative Enercoop est impactée et protège ses client·es.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    enercoop = match_post(
        "Les prix de marché de l'électricité sont particulièrement élevés.",
        alt_text=(
            'Face à une hausse abrupte du marché, Enercoop protège ses client·es. '
            'Même la coopérative Enercoop est impactée.'
        ),
    )
    assert enercoop.matched is True  # // pragma: allowlist secret
    assert enercoop.reason == 'strong_positive'

    drops = [
        'The tea cooperative board game ships Friday.',
        'The co-op owned by its writers board game ships Friday.',
        'Play the co-op of about 5,000 farms game.',
        'The cooperative board game opened a grocery store.',
        'The housing cooperative opened a grocery store for residents.',
        'La coopérative « jeu » sort vendredi.',
        'La coopérative « logement social » ouvre vendredi.',
        'Enercoop prices rose again this winter.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_09() -> None:
    cases = [
        (
            "That brand belonged to a grocers' co-op — 43 independents who met "
            'in Grand Rapids in 1917.'
        ),
        ('Three founders formed a joint worker-owned and community-owned media organization.'),
        (
            'The purchasing and services cooperative helps about 430 independent '
            'natural grocers, with nearly 700 stores, stay competitive.'
        ),
        "A fishers' cooperative gets its first order through a marketplace.",
        "Des associations du Grand Est créent leur propre coopérative d'emploi.",
        (
            'La coopérative Lait Prairies du Boulonnais regroupe des producteurs '
            'engagés dans une agriculture respectueuse.'
        ),
        ("Preston's work helps residents start and grow cooperative businesses."),
        ('An operating grant will get the cooperative launched and running for our first year.'),
        'We speed ran setting up the basics of a new co-op.',
        (
            'La Nef : quand la finance éthique, coopérative et transparente '
            'réinvente la banque du quotidien.'
        ),
        (
            "I'm attending Solar United Neighbors's Neighbors Co-op info session "
            'to help the community go solar.'
        ),
        'The clinic is a non-profit coop that its members run.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    drops = [
        ('Diary of my impulsive ideas: so I can open a non-profit coop and a safe house.'),
        "The grocers' co-op board game ships Friday.",
        'The worker-owned and community-owned board game ships Friday.',
        'The purchasing and services cooperative board game ships Friday.',
        "The fishers' cooperative board game ships Friday.",
        "La coopérative d'emploi de jeu sort vendredi.",
        'La coopérative Lait jeu sort vendredi.',
        'Play the cooperative businesses board game.',
        'The cooperative launched a board game on Friday.',
        'We speed ran setting up the basics of a new co-op game.',
        'La finance éthique, coopérative de jeu sort vendredi.',
        'Neighbors Co-op info session this Thursday, no panels.',
        'A judge granted the state receivership of the health insurance co-op.',
        'Pour Noël, offrez une souscription à Gazcoop. La levée de fonds est en cours.',
        "Dominique Schelcher, PDG de Coopérative U, parle d'inflation.",
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_10() -> None:
    cases = [
        (
            'New Day Films has grown into a cooperative of over 140 filmmakers '
            'who share the work of distribution, operations, and leadership.'
        ),
        (
            'Slí na Feirme is an emerging cooperative of small-scale livestock '
            'farmers rebuilding small-scale animal processing infrastructure.'
        ),
        'Two customer-owned cooperatives dominate Swiss grocery.',
        'Caracole, coopérative de livres audio, réunit quatorze éditeurs.',
        'Il contribue à la création d’une coopérative de planteurs.',
        (
            'Banyan Grove’s members would own the cooperative, one vote each, '
            'whatever they choose to share.'
        ),
        'We want to be a worker co-op that our members actually run.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    ceinture = match_post(
        'Un projet d’exploitation maraîchère aux portes d’Annecy.',
        alt_text=(
            'Créée pour faciliter l’installation de maraîchers, la coopérative '
            'Ceinture Verte va équiper et louer un terrain.'
        ),
    )
    assert ceinture.matched is True  # // pragma: allowlist secret
    assert ceinture.reason == 'strong_positive'

    theta = match_post(
        'Theta ambitionne de proposer une alternative à Facebook.',
        alt_text=(
            'Ce réseau social à but non lucratif, développé sous forme de '
            'coopérative, a séduit près de 100.000 utilisateurs.'
        ),
    )
    assert theta.matched is True  # // pragma: allowlist secret
    assert theta.reason == 'strong_positive'

    taxi = match_post(
        '',
        alt_text=(
            'Tap a Taxi Ireland is Ireland’s driver-owned taxi co-op app, '
            'built for everyday trips and airport journeys.'
        ),
    )
    assert taxi.matched is True  # // pragma: allowlist secret
    assert taxi.reason == 'strong_positive'

    drops = [
        (
            'I want to be a weird little worker’s co-op founder so bad '
            'but the rent is too damn high.'
        ),
        (
            'SFC COOP gives every contributor an equal vote and token value '
            'calibrated to their local cost of living. Explore our cooperative '
            'model: http://www.sfc.tkn.fun/'
        ),
        'Play the cooperative of filmmakers board game.',
        'Play the cooperative of small-scale farmers board-game.',
        'The customer-owned cooperatives board game ships Friday.',
        'The driver-owned taxi co-op board game ships Friday.',
        'Une coopérative de livres de jeu sort vendredi.',
        'Une coopérative de planteurs de jeu sort vendredi.',
        'Ce réseau social de jeu, développé sous forme de coopérative.',
        'They would own the cooperative game, one vote each.',
        'Housing cooperatives are ready to deliver affordable homes.',
        "Help Colorado's driver-owned rideshare: new monthly gifts matched 100%.",
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_extract_alt_text_clips_external_description() -> None:
    embed = {
        'external': {
            'title': 'Mutual credit zine',
            'description': 'x' * 500,
        }
    }
    alt = extract_alt_text(embed)
    assert 'Mutual credit zine' in alt
    assert len(alt) < 500


def test_extract_alt_text_from_hydrated_quote_value() -> None:
    embed = {
        '$type': 'app.bsky.embed.record#view',
        'record': {
            'uri': 'at://did:plc:x/app.bsky.feed.post/3y',
            'value': {'text': 'Quoted mutual credit note', 'embed': None},
        },
    }
    assert 'Quoted mutual credit note' in extract_alt_text(embed)
    assert not is_opaque_record_embed(embed)


def test_is_opaque_record_embed_jetstream_shape() -> None:
    embed = {
        '$type': 'app.bsky.embed.record',
        'record': {
            'uri': 'at://did:plc:x/app.bsky.feed.post/3y',
            'cid': 'bafyreiexample',
        },
    }
    assert is_opaque_record_embed(embed)
    assert extract_alt_text(embed) == ''


class _SpiritScript:
    """Spirit-lane double. Core ``decide`` is unused and would be a test bug."""

    def __init__(self, decision: SpiritDecision | None) -> None:
        self.decision = decision
        self.calls = 0

    def decide(self, haystack: str, *, images: Sequence[str] | None = None) -> Decision | None:
        del haystack, images
        raise AssertionError('core decide called on a spirit-only double')

    def decide_spirit(
        self, haystack: str, *, images: Sequence[str] | None = None
    ) -> SpiritDecision | None:
        del haystack, images
        self.calls += 1
        return self.decision


def _spirit(
    *,
    spirit: float = 0.9,
    voice: float = 0.9,
    account: float = 0.9,
    lift: float = 0.9,
) -> SpiritDecision:
    return SpiritDecision(spirit=spirit, voice=voice, account=account, lift=lift)


def test_spirit_surface_stays_dropped_without_a_decider() -> None:
    repair = match_post('The sewing team at the repair cafe fixed a coat and a shoe.')
    assert repair.matched is False
    assert repair.reason == 'no_match'
    housing = match_post('One challenge of living in co-op housing is individual preference.')
    assert housing.matched is False
    assert housing.reason == 'ambiguous_no_context:co-op'


def test_spirit_voice_and_account_paths_keep() -> None:
    scene = match_post(
        'I woke up out of sorts, walked the cohousing field, and felt human again.',
        decider=_SpiritScript(_spirit(voice=0.99, account=0.40)),
    )
    assert scene.matched is True
    assert scene.reason == 'decision_keep:spirit_voice:0.990'

    explainer = match_post(
        'In cohousing it is easy to connect at common meals and work days.',
        decider=_SpiritScript(_spirit(voice=0.05, account=0.96)),
    )
    assert explainer.matched is True
    assert explainer.reason == 'decision_keep:spirit_account:0.960'


def test_spirit_gate_rejects_theme_lift_and_thin_paths() -> None:
    metaphor = match_post(
        'A shared compute cluster is akin to a tool library.',
        decider=_SpiritScript(_spirit(spirit=0.08, voice=0.19, account=0.20, lift=0.18)),
    )
    assert metaphor.matched is False
    assert metaphor.reason == 'decision_reject:spirit_theme:0.080'

    complaint = match_post(
        'My housing co-op meetings are often a circus.',
        decider=_SpiritScript(_spirit(spirit=0.70, voice=0.95, account=0.57, lift=0.47)),
    )
    assert complaint.matched is False
    assert complaint.reason == 'decision_reject:spirit_lift:0.470'

    fragment = match_post(
        'The community fridge even had this amazing microwave.',
        decider=_SpiritScript(_spirit(spirit=0.90, voice=0.14, account=0.66, lift=0.66)),
    )
    assert fragment.matched is False
    assert fragment.reason == 'decision_reject:spirit_path:0.660'


def test_spirit_solicit_does_not_call_the_decider() -> None:
    script = _SpiritScript(_spirit())
    result = match_post(
        'Please donate to my GoFundMe so I can stock the community fridge.',
        decider=script,
    )
    assert result.matched is False
    assert result.reason == 'solicit_cue_unscored:spirit'
    assert script.calls == 0


def test_spirit_lane_does_not_override_core_or_out_of_scope() -> None:
    from server.decider import FakeDecider

    core = match_post(
        'Mutual credit clearing at the repair cafe beats landlord title.',
        decider=FakeDecider(keep=True, score=0.88),
    )
    assert core.matched is True
    assert core.reason == 'decision_keep:strong_positive:0.880'

    blocked = match_post(
        'Anarcho-capitalism is the real repair cafe.',
        decider=_SpiritScript(_spirit()),
    )
    assert blocked.matched is False
    assert blocked.reason.startswith('entity_out_of_scope:')


def test_unavailable_decider_drops_spirit_candidate() -> None:
    result = match_post(
        'The sewing team at the repair cafe fixed a coat and a shoe.',
        decider=UnavailableDecider(),
    )
    assert result.matched is False
    assert result.reason == 'decision_unscored:spirit'


def test_spirit_surface_word_order() -> None:
    script = _SpiritScript(_spirit(voice=0.2, account=0.91))
    spaced = match_post(
        'A housing co op where neighbors share food and tools.',
        decider=script,
    )
    assert spaced.matched is True
    assert spaced.reason == 'decision_keep:spirit_account:0.910'

    cooperative_housing = match_post(
        'Residents described transitioning into cooperative housing at the center.',
        decider=script,
    )
    assert cooperative_housing.matched is True
    assert cooperative_housing.reason == 'decision_keep:spirit_account:0.910'


def test_cooperative_forms_missed_on_2026_12_11() -> None:
    cases = [
        'La coopérative La Périgourdine mobilise 300 000 euros face au défi climatique.',
        (
            'L’Autorité de la concurrence autorise la fusion des groupes '
            'coopératifs agricoles Terrena et Agrial.'
        ),
        (
            'Polykultur is a consumer-driven cooperative. Our supermarket will be '
            'owned and run by its members.'
        ),
        'Theta, a cooperative-run Danish social network built around groups, drew 86,000 sign-ups.',
        (
            '“Insurance” was originally a cooperative group of people agreeing to share '
            'resources held in reserve.'
        ),
        'There can be no criminal intent in resisting injustice. —Lysander Spooner',
        (
            'Lehigh Valley Dairy Farms is owned by dairy farmers: a national co-op '
            'bought it out of a bankruptcy in 2020.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    cirhyo = match_post(
        'Un adhérent porte un projet près du lac de Vassivière.',
        alt_text=(
            'La coopérative Cirhyo est implantée depuis longtemps en Creuse. '
            'Ici, un élevage existant depuis 1994.'
        ),
    )
    assert cirhyo.matched is True  # // pragma: allowlist secret
    assert cirhyo.reason == 'strong_positive'

    basel = match_post(
        'Basel sports clubs unite to plan a new arena.',
        alt_text=(
            'Four top-level sports clubs in the Basel region have formed a '
            'cooperative to plan a new sports arena.'
        ),
    )
    assert basel.matched is True  # // pragma: allowlist secret
    assert basel.reason == 'strong_positive'

    zakumuka = match_post(
        '',
        alt_text=(
            'ZAKUMUKA COOPERATIVE SEEKS LIVESTOCK MARKETS TO SUPPORT DROUGHT-HIT '
            'FARMERS. Zakumuka Farmers Cooperative is seeking reliable buyers.'
        ),
    )
    assert zakumuka.matched is True  # // pragma: allowlist secret
    assert zakumuka.reason == 'strong_positive'

    drops = [
        'La coopérative TyGAMES c’est pour très bientôt ! Il faudrait encore 23 parts sociales.',
        'La coopérative Lait jeu sort vendredi.',
        'Souscrivez 23 parts sociales de la coopérative BelleÉtoile avant vendredi.',
        'Les groupes coopératifs agricoles de jeu sortent vendredi.',
        'The cooperative livestock breeding study is out.',
        'They formed a cooperative agreement to buy the hall.',
        'They formed a cooperative board game about a sports arena.',
        'The consumer-driven cooperative board game ships Friday.',
        'A cooperative-run game server opens Friday.',
        'A cooperative group of people agreeing to share a board game.',
        'Owned by dairy farmers: a national co-op board game bought the brand.',
        'Iowa’s largest farm cooperative is suing its former CEO.',
        'Red billed Blue Magpies practice cooperative breeding.',
        'At the Consolidated Farmers Cooperative Elevator, the scale ticket is the only scripture.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def _math_bold(text: str) -> str:
    """Mathematical sans-serif bold, the styled header some posts use."""
    out: list[str] = []
    for char in text:
        if 'A' <= char <= 'Z':
            out.append(chr(0x1D5D4 + ord(char) - ord('A')))
        elif 'a' <= char <= 'z':
            out.append(chr(0x1D5EE + ord(char) - ord('a')))
        else:
            out.append(char)
    return ''.join(out)


def test_cooperative_forms_missed_on_2026_12_12() -> None:
    cases = [
        '76% said they were interested in joining or establishing a cooperative.',
        'Joining the Sakri sugar mill cooperative means committing to supply cane.',
        'The association proposed an ONDC-linked Bharat Kirana cooperative.',
        (
            'The cooperative economy we forgot: farmers who once pooled a shipment '
            'of sheep came to own dairies, shops and factories.'
        ),
        'The Lexington Cooperative Market has become a foothold for local food startups.',
        (
            'Takaful is co-operative insurance: members cooperate for their common good '
            'and hold the reserves together.'
        ),
        'Yamato Fisheries Cooperative will repurpose its salmon hatchery.',
        'Une cartographie des plateformes coopératives est en ligne.',
        'L’annuaire des coopératives recense les SCOP et les SCIC.',
        (
            'Community investment co-operatives, or opportunity development '
            'co-operatives, help rural communities access local capital.'
        ),
        'La coopérative du haricot de Tarbes fait face aux canicules.',
        'La coopérative des planteurs de choux de la région lyonnaise.',
        'Une coopérative alimentaire locale avertit ses clients d’une pénurie.',
        'Vizianagaram is preparing elections to 65 cooperative societies.',
        'La ricerca ha coinvolto 250 cooperative, su nuove generazioni di lavoratori.',
        'Dutch dairy co-op FrieslandCampina sold its Romanian operations.',
        'The East London GPU Co-op provides local AI to its members.',
        (
            'Theta hit 86,000 signups, so the open question is governance: '
            "Os&Data's cooperative model has to absorb them."
        ),
        'Présentation de la coopérative à l’école E2C, pour de nouvelles vocations.',
        _math_bold('Presentation de la cooperative a l ecole.'),
        'Pennsylvania made starting a worker co\u2011op easier.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    drops = [
        'They are establishing a cooperative housing project on the block.',
        'They are establishing a cooperative board game this fall.',
        'The sugar mill cooperative board game ships Friday.',
        'The Kirana cooperative board game ships Friday.',
        'The cooperative economy board game ships Friday.',
        'Read the cooperative market economy chapter.',
        'The cooperative market board game ships Friday.',
        'The co-operative insurance board game ships Friday.',
        'The fisheries cooperative board game ships Friday.',
        'Les plateformes coopératives de jeu sortent vendredi.',
        'The community investment co-operative housing lottery closed.',
        'The opportunity development co-operative board game ships Friday.',
        'La coopérative du jeu sort vendredi.',
        'La coopérative du logement est complète.',
        'La coopérative des planteurs de jeu sort vendredi.',
        'La coopérative alimentaire de jeu sort vendredi.',
        'The housing cooperative societies board meets Friday.',
        'The electric cooperative societies filed a rate case.',
        'The 12 cooperative board game ships Friday.',
        'Notes on 12 cooperative breeding pairs.',
        'The dairy co-op board game ships Friday.',
        'The GPU co-op board game ships Friday.',
        "Theta's cooperative model board game ships Friday.",
        'Présentation de la coopérative de jeu vendredi.',
        (
            'The Alliance co-op is handing out millions to its farmer shareholders, '
            'a meaty dividend. #Satire'
        ),
        'Small Press Futures launched a crowdfunder for a cooperatively run bookshop.',
        'Overflow is a cooperative ledger: earn points, then spend them on your own issues.',
        "Ca l'Ordit cooperative housing reaches 60% completion.",
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_13() -> None:
    cases = [
        'Plusieurs exploitations sont accompagnées par la coopérative porcine Cirhyo.',
        'The porcine cooperative is expanding three existing herds.',
        'Alternatives économiques, mensuel édité depuis 1980 par une coopérative.',
        'The Cooperative Nursery School in Urbana is one of the oldest preschools in the area.',
        'Our local art co op gallery has closed after 25 years.',
        'Management at Seminary Co-op Bookstores refused to bargain.',
        'Sem Co-op booksellers say the union was busted after two years without a contract.',
        'The board at the Seminary Co-op had the option to bargain in good faith.',
        "The signup looks odd to non-members because it's legally a co-op.",
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    drops = [
        'La coopérative porcine de jeu sort vendredi.',
        'Un mensuel édité depuis 1980 par une coopérative de jeu.',
        'The cooperative nursery school board game ships Friday.',
        'The cooperative nursery opened for spring seedlings.',
        'The art co op gallery board game ships Friday.',
        'The co-op bookstore board game ships Friday.',
        'The co-op bookseller board game ships Friday.',
        'The seminary co-op board game ships Friday.',
        "It's legally a co-op apartment, so the board must approve the sublet.",
        "It's legally a co-op building with a rental unit.",
        "It's not legally a co-op, just a group chat.",
        'Pub quiz cooperative returned a surplus spent on curry.',
        'The Rego Park co-op upgraded its attic insulation.',
        'Brie was half price in the co op.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_14() -> None:
    cases = [
        (
            'Cocoa cooperatives in Uganda’s Rwenzori region help smallholder '
            'farmers meet Organic and Fairtrade standards.'
        ),
        'Worker co-operatives for the 21st century address inequality through worker-ownership.',
        'Most Ace Hardwares are independently owned and the governing structure is a co-op.',
        "I'm working one of my shifts at my art co-op.",
        (
            'One of my co-op authors moved to a traditional publisher. '
            'We vote in January on whether we remain a co-op.'
        ),
        (
            "Want a book that isn't on our shelves? Special orders close today "
            "if you aren't local to our co-op."
        ),
        'Former Apple store workers launched a repair co-op for out-of-warranty repairs.',
        'They are opening a tech repair co-op after the unionized store closed.',
        'Can a seaweed cooperative trace a rejected lot through its post-harvest training?',
        (
            'Cooperative marketing organizations for Hopi craftspeople are '
            'available on-reservation and off.'
        ),
        (
            'In Burin, the local farm cooperative is hosting solidarity presence '
            'volunteers and demanding a farmer’s freedom.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    title = match_post('"Mutual Aid As A Factor Of Evolution", Kropotkin (1902)')
    assert title.matched is True  # // pragma: allowlist secret
    assert title.reason == 'strong_positive'

    biology = match_post(
        'Not to get all Kropotkin up in this discourse, but an ability to work '
        'together is an evolutionary superpower, both in organisms and political movements.'
    )
    assert biology.matched is False
    assert biology.reason == 'hard_negative'

    drops = [
        'The cocoa cooperative board game ships Friday.',
        'The worker co-operative board game ships Friday.',
        'The repair co-op board game ships Friday.',
        'The co-op authors board game ships Friday.',
        'A story in Writers Co-op Production’s anthology is out this week.',
        'The seaweed cooperative board game ships Friday.',
        'The cooperative marketing organization board game ships Friday.',
        'The local farm cooperative board game ships Friday.',
        "Iowa's largest farm cooperative is suing its former CEO.",
        'The Lansing Bike Co-op gave away free bikes to local families.',
        'Say a bike co-op takes requests by email and sorts them with a model.',
        'Visited a basement pool at a 1920s co-op.',
        'Go to your local co-op and buy a bag of cinnamon.',
        'At a repair café, volunteers fix lamps on Saturday.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_15() -> None:
    cases = [
        (
            'The Rendezvous is going co-op. Cooperative restaurants are rare, '
            'especially in a multi-stakeholder format.'
        ),
        "Turners Falls' Rendezvous restaurant to go co-op after nineteen years.",
        (
            'Éiru Farm is a cooperative land-ownership model being pioneered '
            'for new agricultural entrants with no access to land.'
        ),
        (
            'Vienna Insurance Group joins the International Cooperative and '
            'Mutual Insurance Federation.'
        ),
        (
            'Luis Razeto’s Cooperative Enterprise and Market Economy is a tool '
            'for building a world beyond capitalism.'
        ),
        (
            'The Karnataka Souharda Amendment Bill proposes stricter audit '
            'follow-up for co-operative institutions.'
        ),
        (
            'Jamie Encinas teaches which mesquite pods are safe to eat at '
            'San Xavier Co-op Farm south of Tucson.'
        ),
        ('Co-op Cloud is holding another call for its Prefigurative Governance panel.'),
        ('Union Coop, the UAE’s largest consumer co-op, opened a gym at its Dubai centre.'),
        'Be the friendly face of the Big Solar Co-op.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    bookchin = match_post('Bookchin called this municipalism a rational society of assemblies.')
    assert bookchin.matched is True  # // pragma: allowlist secret
    assert bookchin.reason == 'strong_positive'

    cookies = match_post('Whoever makes the cookies for the olympia food co-op deserves an award')
    assert cookies.matched is False
    assert cookies.reason == 'hard_negative'

    bananas = match_post(
        'This is what Bookchin referred to as Socialism (or a Rational Society).',
        alt_text=(
            'In South Korea, supermarkets often offer bananas at varying levels '
            'of ripeness so customers can eat them over several days.'
        ),
    )
    assert bananas.matched is False
    assert bananas.reason == 'hard_negative'

    drops = [
        'Halo is going co-op mode in the December update.',
        'The cooperative restaurants board game ships Friday.',
        'A cooperative land-ownership model for housing apartments opened.',
        'We build finance systems from cooperative enterprise to crypto-aware accounting.',
        "Britain's Co-op, the member-owned food retailer, named a new chief executive.",
        'The co-op farm board game ships Friday.',
        'The co-op cloud board game ships Friday.',
        'The consumer co-op board game ships Friday.',
        'The electric co-op suspects an osprey knocked out the transformer.',
        'I would join a co-op where everyone pooled their VHS tapes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_16() -> None:
    cases = [
        (
            'all set up to switch my Etsy store over to Artisan’s Coop. '
            'The seller terms of service finally loaded.'
        ),
        (
            'Tracy McIntyre, executive director of the Montana Council of '
            'Cooperatives and the Montana Cooperative Development Center.'
        ),
        (
            'A workspace where small co-ops form, vote and share ownership '
            'of software they build together.'
        ),
        (
            'Turn it over to the employees who do the work to, through a '
            'cooperative, lead, manage and run it.'
        ),
        'Cooperative label: Red Brick Records, a musicians’ collective.',
        (
            'In Mozambique, women organized in cooperatives like Real Reciclagem '
            'are turning waste collection into a livelihood.'
        ),
        (
            'Ten thousand garages, one cooperative. electr0motiv helps builders '
            'convert older cars, trucks, boats and bikes to electric, together.'
        ),
        (
            'Rencontre avec les acteurs de la coopérative À Té Matnik, '
            'spécialisée dans la transition énergétique.'
        ),
        (
            'Le centre plein air ouvre mercredi. Selon la directrice générale '
            'de la coopérative, Céline Parent, la pluie ne change rien.'
        ),
        'Yolla Co-op is opening another rural merchandise store.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    perigord = match_post(
        'La coopérative La Périgourdine mobilise 300 000 euros face au défi climatique.'
    )
    assert perigord.matched is True  # // pragma: allowlist secret
    assert perigord.reason == 'strong_positive'

    care = match_post(
        'The Prime Minister committed to putting co-operative principles at the '
        'heart of the new National Care Service.'
    )
    assert care.matched is False
    assert care.reason == 'hard_negative'

    principles = match_post('The worker co-op posted its co-operative principles on the shop wall.')
    assert principles.matched is True  # // pragma: allowlist secret
    assert principles.reason == 'strong_positive'

    drops = [
        "Artisan's co-op game ships Friday.",
        'It will help with my editing for Payday Report, a labour news co-op.',
        'They signed through a cooperative agreement with the county.',
        'I would love to join a compute co-op and buy the GPUs together.',
        'La coopérative TyGAMES c’est pour très bientôt.',
        'La directrice générale de la coopérative de logement a signé.',
        'The electric co-op suspects an osprey knocked out the transformer.',
        "Britain's Co-op named a new chief executive.",
        'Whoever makes the cookies for the olympia food co-op deserves an award',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_17() -> None:
    cases = [
        (
            'ACORE will be the first co-op created since legislators changed '
            'Maryland law last year to streamline the creation of worker-owned businesses.'
        ),
        (
            'Those same workers at Apple’s Towson store who made history are '
            'uniting again to be the first co-op formed under a new Maryland law!'
        ),
        'Cabbies plan to form an insurance co-op to counter surging premiums.',
        (
            'From 23 Seattle climbers and a single ice axe to a global outdoor '
            'co-op: REI’s founding story shows how shared ownership can build '
            'stronger communities.'
        ),
        (
            'The Parallax Photographic Co-op was set up by four friends as a '
            'workers-run co-operative focussing on selling film and photographic supplies.'
        ),
        (
            'Tirlán and Lakeland Dairies are exploring a merger that could create '
            'an Irish farmer-owned and controlled co-op with the scale to compete.'
        ),
        (
            'Former employees filed paperwork to open Acore, a worker-owned tech '
            "repair shop in Hampden, under Maryland's new cooperative law."
        ),
        (
            'Come meet our members and learn about how the cooperative business '
            'model is the future of Vtuber orgs!'
        ),
        'Public AI Switzerland is a pioneering AI cooperative owned by its members.',
        (
            "Lors de l'assemblée générale de la coopérative viticole Les Hauts "
            'de Montrouge, le président a présenté le millésime.'
        ),
        (
            'Ontario is supporting the Matawa Health Cooperative to expand '
            'community gardens and help communities store food.'
        ),
        'Colorado Drivers Cooperative proves what happens when workers own the platform.',
        (
            'The Italian cooperative said its acquisition of the Monteforte '
            'winery helped lift sales.'
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    wish = match_post('In 2028, I want to have at least one worker co-op amongst my clients.')
    assert wish.matched is False
    assert wish.reason == 'hard_negative'

    still = match_post('We want to be a worker co-op that our members actually run.')
    assert still.matched is True  # // pragma: allowlist secret
    assert still.reason == 'strong_positive'

    drops = [
        'AMERICA NEEDS TO FIND COOPERATIVE LAW ENFORCEMENT AND MILITARY STAFFS.',
        'REI Co-Op Members: REI Outlet Extra Savings on One Item - 20% Off',
        'The farmer-owned and controlled co-op board game ships Friday.',
        'The insurance co-op board game ships Friday.',
        'The workers-run co-operative board game ships Friday.',
        'The health cooperative board game ships Friday.',
        'The cooperative business model board game ships Friday.',
        'Play the cooperative board game where workers own the platform.',
        "Help Colorado's driver-owned rideshare: new monthly gifts matched 100%.",
        'The worker owned electric cooperative posted a new rate notice.',
        'A judge granted the state receivership of the health insurance co-op.',
        'Surgeres - Laiterie coopérative à Surgères, Charente-Maritime.',
        'The electric co-op suspects an osprey knocked out the transformer.',
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_18() -> None:
    cases = [
        ("Heureuse de vous annoncer qu'hier, je suis devenue associée de la CAE COOP'ALPHA."),
        (
            'La première coopérative de transformation du fumier en gaz naturel '
            'au Québec réunit douze producteurs laitiers et un fromager.'
        ),
        (
            'La Rochelle : en dix ans, l’innovante coopérative d’activités et '
            'd’emplois Coapi a vu passer près de 90 entrepreneurs-salariés.'
        ),
        (
            "L'immense coopérative normande Agrial doit entériner l'absorption "
            'de Terrena, un géant agricole coopératif.'
        ),
        (
            'The Gujarat Cooperative Milk Marketing Federation, the apex body '
            'that markets Amul, is planning a dairy development initiative.'
        ),
        (
            'Former Apple store workers are setting up a repair service. '
            "It's a worker-owned and operated co-op."
        ),
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    clipped = match_post(
        (
            "Ce genre de petites prouesses, c'était inspirant en 2002. "
            "Aujourd'hui, c'est juste inquiétant."
        ),
        alt_text=(
            'Après des années d’embûches, 12 producteurs laitiers et un fromager '
            'peuvent enfin s’attaquer au fumier de vache. La première coopérative de transformatio'
        ),
    )
    assert clipped.matched is True  # // pragma: allowlist secret
    assert clipped.reason == 'strong_positive'

    singular = match_post('Le moyen, rejoindre la coopérative d’activité et d’emploi coop alpha.')
    assert singular.matched is True  # // pragma: allowlist secret
    assert singular.reason == 'strong_positive'

    drops = [
        'Une coopérative de transformation de jeu sort vendredi.',
        'The cooperative milk marketing federation board game ships Friday.',
        'The worker-owned and operated co-op board game ships Friday.',
        'The worker-owned electric co-op posted a new rate notice.',
        'Housing cooperatives are ready to deliver affordable homes.',
        "Help Colorado's driver-owned rideshare: new monthly gifts matched 100%.",
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_19() -> None:
    cases = [
        (
            "ShopRite isn't one company. It's a co-op: about 50 grocery companies "
            'jointly own Wakefern, the buying and warehouse operation behind the '
            'ShopRite name.'
        ),
        'The East London GPU Cooperative is a great idea.',
        'Co-ops are owned by their members so the people who work in them have a real stake.',
        'Westminster Council is backing a new community energy co-op set to launch in 2027.',
        'THE key role played by the East Clare Co-op and its Store Manager, Pakie Minogue.',
        'Nikola is running a filmmaking co-op in Belgrade as Serbian film funding has been halted.',
        'I Street Art Studios becomes artist-cooperative and starts an affiliate program.',
        'New Cooperative Insider: 15 stories from across the movement and the new ICA Board.',
        'INCOM, la coopérative qui fait des chauffeurs VTC des entrepreneurs-salariés.',
        (
            'Renaud Keutgen a lancé une coopérative visant à relocaliser la chaîne '
            'de production de pain.'
        ),
        (
            'Cascadia and Greater Vancouver Community credit unions will combine, '
            'merging with a Vancouver cooperative.'
        ),
        ('Joint-stock templates distort Civil Law cooperative CET1 reserves and mutual own funds.'),
        'Joint-stock English templates distort cooperative balance sheets.',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    gpu_card = match_post(
        'Co-op AI is a great idea!',
        alt_text='The East London GPU Cooperative is a great idea: a trusted community.',
    )
    assert gpu_card.matched is True  # // pragma: allowlist secret
    assert gpu_card.reason == 'strong_positive'

    bakery_card = match_post(
        'Quatre personnes réunies dans une cuisine aimeraient faire de la boulangerie.',
        alt_text=(
            'Renaud Keutgen a lancé une coopérative visant à relocaliser la chaîne '
            'de production de pain.'
        ),
    )
    assert bakery_card.matched is True  # // pragma: allowlist secret
    assert bakery_card.reason == 'strong_positive'

    drops = [
        'The East London GPU Cooperative board game ships Friday.',
        'The filmmaking co-op board game ships Friday.',
        'The community energy co-op share offer closes Friday.',
        'The artist-cooperative board game ships Friday.',
        'Housing cooperatives are ready to deliver affordable homes.',
        'Housing co-ops are owned by their members.',
        'Student co-ops are owned by their members.',
        'The worker-owned electric co-op posted a new rate notice.',
        'East of England Co-op partners with Deliveroo to grow express delivery.',
        'A holiday gift guide of watercolors at a lovely cooperative #BayArea gallery.',
        'The credit union cyberattack also hit a cooperative bank.',
        (
            'The credit union outage left members without online banking '
            'and the cooperative issued a notice.'
        ),
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_20() -> None:
    cases = [
        (
            'Média indépendant depuis 1988, Politis est une coopérative qui '
            'appartient à ses salarié-es, ses lectrices et lecteurs, et plus '
            'de trente associations partenaires.'
        ),
        (
            'My goal for 2027 is to grow Subvert co-op to 100,000 members '
            'and to figure out how we can own a building in New York and/or Berlin'
        ),
        (
            'Limagrain décroche l’or aux Trophées de l’innovation coopérative '
            '2026 avec LifyWheat, un blé naturellement riche en fibres.'
        ),
        (
            'Big advocate for the idea that after a business reaches a certain '
            'dollar amount in gross profit, it has to become a co-op '
            "(if it isn't already)."
        ),
        "Keepin' It Local with the Boise Co-Op",
        'check out moscowinvestment.coop',
        'Community Yoga with Collective Yoga Co-Op at Edgebrook (Dec 19)',
    ]
    for text in cases:
        result = match_post(text)
        assert result.matched is True, text  # // pragma: allowlist secret
        assert result.reason == 'strong_positive', text

    drops = [
        'Une coopérative qui appartient au jeu sort vendredi.',
        'The Subvert co-op board game ships Friday.',
        'The innovation coopérative board game ships Friday.',
        'The sequel has to become a co-op game next year.',
        'The Boise Co-Op board game ships Friday.',
        'The yoga co-op board game ships Friday.',
        (
            'Small Nottingham non-profit cooperative providing free dinners '
            'to all trans-fem identifying people.'
        ),
        (
            'Planning meetings continue for Nottingham Green Festival, '
            'organised by a volunteer cooperative planning group.'
        ),
        'Housing cooperatives are ready to deliver affordable homes.',
        'The worker-owned electric co-op posted a new rate notice.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text

    dining = match_post(
        "[Event] Doll's Dining Co-op",
        alt_text=(
            "Doll's Dining Co-op Small Nottingham non-profit cooperative "
            'providing free dinners to all trans-fem identifying people. '
            'https://ko-fi.com/dollsdiningnottingham'
        ),
    )
    assert dining.matched is False

    festival = match_post(
        '[Event] Nottingham Green Festival Planning',
        alt_text=(
            'Planning meetings continue for Nottingham Green Festival, '
            'a sustainable-themed festival, organised by a volunteer '
            'cooperative planning group.'
        ),
        author_did='did:plc:softpriorfestival000000000001',
        soft_prior_dids={'did:plc:softpriorfestival000000000001'},
    )
    assert festival.matched is False


def test_cooperative_forms_missed_on_2026_12_21() -> None:
    cases = [
        ('"Science has always been a collective effort. It is time the ownership was too."'),
        (
            'Le 20 décembre 1900 : Fondation du moulin à huile coopératif '
            'de Saint-Jean-la-Rivière. La première coopérative oléicole '
            'créée dans le département des Alpes-Maritimes.'
        ),
        'New Zealand regulator told to reconsider Foodstuffs merger application',
        (
            'Lancaster Music Co-op will re-open in 2027 and a last bit of '
            'fundraising has created this new compilation album!'
        ),
        (
            'Most small businesses shutter when the owners retire. In rural '
            'Colorado, this co-op is keeping jobs alive. #EmployeeOwnership'
        ),
    ]
    ergo = match_post(
        cases[0],
        alt_text=(
            'Ergo Labs Cooperative is building a map of what science has '
            'established. Owned by the people who build it.'
        ),
    )
    assert ergo.matched is True  # // pragma: allowlist secret
    assert ergo.reason == 'strong_positive'

    olive = match_post(cases[1])
    assert olive.matched is True  # // pragma: allowlist secret
    assert olive.reason == 'strong_positive'

    foodstuffs = match_post(
        cases[2],
        alt_text=(
            "New Zealand's Commerce Commission has been directed to "
            'reconsider a merger application from Foodstuffs, a major '
            'supermarket cooperative.'
        ),
    )
    assert foodstuffs.matched is True  # // pragma: allowlist secret
    assert foodstuffs.reason == 'strong_positive'

    music = match_post(cases[3])
    assert music.matched is True  # // pragma: allowlist secret
    assert music.reason == 'strong_positive'

    employee = match_post(cases[4])
    assert employee.matched is True  # // pragma: allowlist secret
    assert employee.reason == 'strong_positive'

    drops = [
        'The Labs Cooperative board game ships Friday.',
        'The supermarket cooperative board game ships Friday.',
        'Une coopérative oléicole de jeu sort vendredi.',
        'The music co-op board game ships Friday.',
        'The employee ownership co-op board game ships Friday.',
        ('A FREE FOOD COOP FARM. HOUSING for unhomed people. Pro-democracy activist university.'),
        'Housing cooperatives are ready to deliver affordable homes.',
        'The worker-owned electric co-op posted a new rate notice.',
        'PDG de Coopérative U : la raclette remplacera les plats de fête.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text

    slogan = match_post(
        'A FREE FOOD COOP FARM. HOUSING for unhomed people. Pro-democracy activist university.'
    )
    assert slogan.matched is False
    assert slogan.reason == 'hard_negative'


def test_cooperative_forms_missed_on_2026_12_22() -> None:
    peninsula = match_post(
        'Peninsula Co-op is planning to open a new small-format grocery '
        "and convenience store in Victoria's Chinatown next summer."
    )
    assert peninsula.matched is True  # // pragma: allowlist secret
    assert peninsula.reason == 'strong_positive'

    grocery = match_post(
        "New Co-op grocery store coming to Victoria's Chinatown",
        alt_text=(
            "Peninsula Co-op planning new grocery store in Victoria's Chinatown "
            'Peninsula Co-op is planning to open a new small-format grocery '
            "and convenience store in Victoria's Chinatown next summer."
        ),
    )
    assert grocery.matched is True  # // pragma: allowlist secret
    assert grocery.reason == 'strong_positive'

    rochdale = match_post(
        'On 21 December 1844, the Rochdale Society of Equitable Pioneers '
        "opened their first consumers' cooperative store at 31 Toad Lane."
    )
    assert rochdale.matched is True  # // pragma: allowlist secret
    assert rochdale.reason == 'strong_positive'

    retail = match_post(
        'It was the 1st successful cooperative retail store to be run by its working class members.'
    )
    assert retail.matched is True  # // pragma: allowlist secret
    assert retail.reason == 'strong_positive'

    subvert = match_post('Subvert is a cooperative-owned music marketplace.')
    assert subvert.matched is True  # // pragma: allowlist secret
    assert subvert.reason == 'strong_positive'

    french = match_post(
        'Média 100 % indépendant constitué en coopérative et appartenant '
        'à ses salariés, Alternatives Economiques fait figure d exception.'
    )
    assert french.matched is True  # // pragma: allowlist secret
    assert french.reason == 'strong_positive'

    our_table = match_post(
        'Narendra Varma, co-founder of Our Table Cooperative near Portland, '
        "Oregon, has seen his farm's harvests cut in half."
    )
    assert our_table.matched is True  # // pragma: allowlist secret
    assert our_table.reason == 'strong_positive'

    catalyst = match_post(
        'Back by popular demand, we bring you 2026 edition of PUDL Wrapped.',
        alt_text='2026 PUDL Wrapped - Catalyst Cooperative',
    )
    assert catalyst.matched is True  # // pragma: allowlist secret
    assert catalyst.reason == 'strong_positive'

    mec = match_post('I miss the old MEC, when Mountain Equipment was actually a Co-Op.')
    assert mec.matched is True  # // pragma: allowlist secret
    assert mec.reason == 'strong_positive'

    medicoop = match_post(
        'La journée marathon de MEDICOOP France. Elles sont allées à la '
        'rencontre de divers publics pour faire connaître la coopérative.'
    )
    assert medicoop.matched is True  # // pragma: allowlist secret
    assert medicoop.reason == 'strong_positive'

    mutuals = match_post(
        "More responses from the UK #coops and #mutuals sector to Burnham's ten-year plan"
    )
    assert mutuals.matched is True  # // pragma: allowlist secret
    assert mutuals.reason == 'strong_positive'

    drops = [
        'The Peninsula Co-op board game ships Friday.',
        'The Co-op grocery store in Doune was closed after the theft.',
        'I bought milk at the Co-op grocery store.',
        "The consumers' cooperative board game ships Friday.",
        'The cooperative retail store board game ships Friday.',
        'The cooperative-owned board game ships Friday.',
        'Une coopérative constituée en coopérative de jeu sort vendredi.',
        'The Our Table Cooperative board game ships Friday.',
        'The Catalyst Cooperative board game ships Friday.',
        'Mountain Equipment co-op board game ships Friday.',
        (
            'I was the bulk-food buyer for my housing co-op for years. '
            'A $4 liter of the almond milk people wanted contained 9 almonds.'
        ),
        (
            "[Event] Notts Dining Co-op We're building a community where we "
            'can feed each other. Come down for some pay-what-you-can vegan food.'
        ),
        'Housing cooperatives are ready to deliver affordable homes.',
        'The worker-owned electric co-op posted a new rate notice.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text

    almond = match_post(
        'I was the bulk-food buyer for my housing co-op for years. Based on '
        'the fat + protein content, a $4 liter of the almond milk people '
        'wanted contained 9 almonds.'
    )
    assert almond.matched is False
    assert almond.reason == 'hard_negative'

    dining = match_post(
        '[Event] Notts Dining Co-op',
        alt_text=(
            'Notts Dining Co-op Lacking community? Struggling to afford good '
            "food? We're building a community where we can feed each other "
            'and make new friends. Why not come down for some pay-what-you-can '
            'vegan food?'
        ),
        author_did='did:plc:softpriordining0000000000001',
        soft_prior_dids={'did:plc:softpriordining0000000000001'},
    )
    assert dining.matched is False
    assert dining.reason == 'hard_negative'


def test_cooperative_forms_missed_on_2026_12_23() -> None:
    heating = match_post(
        'Rochester District Heating Cooperative is the only customer-owned, '
        'nonprofit thermal energy cooperative in New York State.'
    )
    assert heating.matched is True  # // pragma: allowlist secret
    assert heating.reason == 'strong_positive'

    farm = match_post(
        'Route 9 Cooperative, a farm co-op in eastern Ohio, is working to produce acorn flour.'
    )
    assert farm.matched is True  # // pragma: allowlist secret
    assert farm.reason == 'strong_positive'

    fishing = match_post(
        'Fisherman’s Co-operative suing Manitoba, alleging activity from '
        'Hydro has devastated fishing industry'
    )
    assert fishing.matched is True  # // pragma: allowlist secret
    assert fishing.reason == 'strong_positive'

    creamery = match_post(
        'First presentation is Phyllie talking about the history of '
        'Co-op Creameries (butter, not cheese or ice cream)'
    )
    assert creamery.matched is True  # // pragma: allowlist secret
    assert creamery.reason == 'strong_positive'

    refinery = match_post(
        'Five 750-ton ARDS reactors built in Japan for the Co-op Refinery '
        "Complex's NewGrade Upgrader in Regina made a massive journey."
    )
    assert refinery.matched is True  # // pragma: allowlist secret
    assert refinery.reason == 'strong_positive'

    sector = match_post(
        'The Canadian co-op sector faces challenges that co-op leaders are ranking in this survey.'
    )
    assert sector.matched is True  # // pragma: allowlist secret
    assert sector.reason == 'strong_positive'

    bar = match_post(
        'The Brass Strap Co-op has announced that they have signed a lease '
        'to open a lesbian and queer bar in Minneapolis!'
    )
    assert bar.matched is True  # // pragma: allowlist secret
    assert bar.reason == 'strong_positive'

    grocery = match_post(
        'We ended our small business tour at the West Chester Co-Op, a '
        'community-owned full service grocery store.'
    )
    assert grocery.matched is True  # // pragma: allowlist secret
    assert grocery.reason == 'strong_positive'

    finance = match_post('A tutorial on how cooperative finance (and CUs) work is now airing.')
    assert finance.matched is True  # // pragma: allowlist secret
    assert finance.reason == 'strong_positive'

    alternatives = match_post(
        'How do we build #cooperative alternatives for #AI in a world dominated by #bigtech?'
    )
    assert alternatives.matched is True  # // pragma: allowlist secret
    assert alternatives.reason == 'strong_positive'

    buying = match_post(
        'A Sydney co-op of 20 cut weekly fruit and veg spending by about '
        '80%. It spans eight share houses.'
    )
    assert buying.matched is True  # // pragma: allowlist secret
    assert buying.reason == 'strong_positive'

    minnesota = match_post(
        'Kwik Trip got into the 1-35 corridor just south of Duluth.',
        alt_text=('Small Minnesota co-op sells all of its convenience stores to Kwik Trip'),
    )
    assert minnesota.matched is True  # // pragma: allowlist secret
    assert minnesota.reason == 'strong_positive'

    drops = [
        'The thermal energy cooperative board game ships Friday.',
        'The farm co-op board game ships Friday.',
        'The farming co-op simulator launches Friday.',
        'The fishermen’s co-op board game ships Friday.',
        'The Co-op Creameries board game ships Friday.',
        'The Co-op Refinery board game ships Friday.',
        'The co-op sector board game ships Friday.',
        'A co-op of 4 players cut weekly fruit spending in the board game.',
        'The Minnesota co-op board game ships Friday.',
        'A 2027 Cooperative Wildfire System commitment funds fuel reduction.',
        'The worker-owned electric co-op posted a new rate notice.',
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_cooperative_forms_missed_on_2026_12_24() -> None:
    insurance = match_post(
        'Facing rising insurance premiums and the financial instability of '
        'New York City’s largest taxi insurer, drivers are organizing an '
        'insurance cooperative of their own to lower costs and protect '
        'their livelihoods.'
    )
    assert insurance.matched is True  # // pragma: allowlist secret
    assert insurance.reason == 'strong_positive'

    repair = match_post(
        'nice! #maryland #apple #unions #righttorepair #co-ops',
        alt_text=(
            'Apple’s First Unionized Store Closed in Maryland. Now Former '
            'Employees Are Launching Their Own Business Seven former Apple '
            'employees are taking advantage of a new Maryland law to launch '
            'their own co-op repair shop.'
        ),
    )
    assert repair.matched is True  # // pragma: allowlist secret
    assert repair.reason == 'strong_positive'

    rei = match_post(
        'www.coworker.org/petitions/de...',
        alt_text=(
            'Democratic Control of REI Co-op Matters! REI is a '
            '&#39;member-owned&#39; co-op, which means something to many of us.'
        ),
    )
    assert rei.matched is True  # // pragma: allowlist secret
    assert rei.reason == 'strong_positive'

    democracy = match_post(
        "I heard about democracy but I've never seen it in practice except at a co-op"
    )
    assert democracy.matched is True  # // pragma: allowlist secret
    assert democracy.reason == 'strong_positive'

    farm = match_post(
        'The Webatuck Valley Farm Collaborative is reshaping the food system '
        'by investing in essential infrastructure and farm cooperative '
        'development in the Hudson Valley.'
    )
    assert farm.matched is True  # // pragma: allowlist secret
    assert farm.reason == 'strong_positive'

    grain = match_post(
        'Punjab plans 5.29 lakh tonnes of cooperative grain storage; hiring '
        'assurances cover about two lakh tonnes.'
    )
    assert grain.matched is True  # // pragma: allowlist secret
    assert grain.reason == 'strong_positive'

    finance = match_post(
        'NCDC disbursed ₹70,710 crore in Apr–Nov 2026; 77.3% went to marketing. '
        'How cooperative loans and the ₹2,000 crore government grant differ: '
        'https://makhanamornings.com/stories/ncdc-cooperative-finance-disbursements-november-2026-loan-application/'
    )
    assert finance.matched is True  # // pragma: allowlist secret
    assert finance.reason == 'strong_positive'

    car = match_post(
        'As a Vancouver old timer, I remember visiting the Vancouver car coop '
        '(Cooperative auto network, now Modo) in its East Van office.'
    )
    assert car.matched is True  # // pragma: allowlist secret
    assert car.reason == 'strong_positive'

    data = match_post(
        'NASA Acres received a $936,310 USDA grant for its 4-C System, a '
        'secure data cooperative that lets farmers use agricultural data and '
        'keep control of it.'
    )
    assert data.matched is True  # // pragma: allowlist secret
    assert data.reason == 'strong_positive'

    nef = match_post(
        'La banque éthique lyonnaise La Nef en pleine transformation',
        alt_text=(
            'La Nef, banque éthique coopérative, reste fidèle à son credo de '
            "donner du sens à l'argent en finançant des projets à impacts positifs."
        ),
    )
    assert nef.matched is True  # // pragma: allowlist secret
    assert nef.reason == 'strong_positive'

    publishing = match_post(
        'Les statuts de la coopérative (SCIC) sont signés ! '
        "Mais la première coopérative d'édition et de distribution de jeux "
        'est officiellement lancée !!!'
    )
    assert publishing.matched is True  # // pragma: allowlist secret
    assert publishing.reason == 'strong_positive'

    recycling = match_post(
        '',
        alt_text=(
            'The municipality of Saint-Colomban has secured the permanent '
            'protection of approximately 31 hectares following a capital '
            'injection of $553,785 from the Tricentris recycling cooperative.'
        ),
    )
    assert recycling.matched is True  # // pragma: allowlist secret
    assert recycling.reason == 'strong_positive'

    women = match_post(
        'MOZAMBICO | Il mare a chi lo custodisce',
        alt_text=(
            'Sette riserve marine, cooperative a prevalenza femminile e un '
            'modello di sviluppo che concilia tutela della biodiversità.'
        ),
    )
    assert women.matched is True  # // pragma: allowlist secret
    assert women.reason == 'strong_positive'

    worker = match_post(
        'Should management or labor own AI gains???',
        alt_text=(
            'A worker-owned software company in Argentina says AI helped it '
            'increase capacity by 30% without firing anyone.'
        ),
    )
    assert worker.matched is True  # // pragma: allowlist secret
    assert worker.reason == 'strong_positive'

    drops = [
        'The insurance cooperative board game ships Friday.',
        'The co-op repair shop board game ships Friday.',
        'The farm cooperative development board game ships Friday.',
        'The cooperative grain storage board game ships Friday.',
        'The data cooperative board game ships Friday.',
        'The recycling cooperative board game ships Friday.',
        'The car co-op board game ships Friday.',
        "Iowa's largest farm cooperative is suing its former CEO.",
        'The Lansing Bike Co-op gave away free bikes to local families.',
        'Say a bike co-op takes requests by email and sorts them with a model.',
        'A judge granted the state receivership of the health insurance co-op.',
        'Housing cooperatives are ready to deliver affordable homes.',
        'The worker-owned electric co-op posted a new rate notice.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_feed_audit_2026_12_25() -> None:
    shared = match_post(
        'Thank you to our supporters, investors, partners, and most of all '
        'our members for a 2026 full of activity. Lending, investing, '
        'conference attendance, & capacity all increased, empowering us to '
        'support members in creating a cooperative economy meant for all.'
    )
    assert shared.matched is True  # // pragma: allowlist secret
    assert shared.reason == 'strong_positive'

    kwanzaa = match_post(
        'www.thenews.coop/kwanzaa-afri... #Kwanzaa',
        alt_text=(
            'Kwanzaa: African Americans end the year with celebration of '
            'co-op economics The festival, created by leaders of the Black '
            'Power movement in the 1960s, is focused on ways to benefit '
            'communities'
        ),
    )
    assert kwanzaa.matched is True  # // pragma: allowlist secret
    assert kwanzaa.reason == 'strong_positive'

    bicycle = match_post(
        'Merry Christmas from the Village Bicycle Cooperative! As we wind '
        'down the year, we want to thank all our volunteers, donors, and '
        'partner organizations for making our work possible and helping '
        'advance our mission.'
    )
    assert bicycle.matched is True  # // pragma: allowlist secret
    assert bicycle.reason == 'strong_positive'

    multi = match_post(
        'MSCARO starts with 53 multi-state cooperatives; 34 are credit and '
        'thrift societies. Deposits and advances count as well as receipts.'
    )
    assert multi.matched is True  # // pragma: allowlist secret
    assert multi.reason == 'strong_positive'

    banking = match_post('Free banking in Scotland: competitive note issue without a central bank.')
    assert banking.matched is True  # // pragma: allowlist secret
    assert banking.reason == 'strong_positive'

    drops = [
        'Free banking with tokenized money: Zelzner, Sebastian',
        'Free banking with tokenized money: Zelzner, Sebastian NEP/RePEc link to paper',
        'The cooperative economy board game ships Friday.',
        'The co-op economics board game ships Friday.',
        'The bicycle cooperative board game ships Friday.',
        'The multi-state cooperative board game ships Friday.',
        'The Lansing Bike Co-op gave away free bikes to local families.',
        'Say a bike co-op takes requests by email and sorts them with a model.',
        'Housing cooperatives are ready to deliver affordable homes.',
        'The worker-owned electric co-op posted a new rate notice.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_feed_audit_2026_12_26() -> None:
    store = match_post(
        'Patronize Subvert to support artists directly and get music downloads to play.',
        alt_text=(
            'It is a cooperative music store where members run the show: '
            'each gets one vote, every group elects its own board seats.'
        ),
    )
    assert store.matched is True  # // pragma: allowlist secret
    assert store.reason == 'strong_positive'

    members = match_post(
        'Co-op members pay nothing. Ownership has its privileges.\n\n'
        'www.subvert.fm/arcanesynthe...\n\n@subvert.fm'
    )
    assert members.matched is True  # // pragma: allowlist secret
    assert members.reason == 'strong_positive'

    village = match_post(
        'A proposed cooperative in Kuching could help residents earn income '
        'through services and maintenance work.',
        alt_text='Kuching Village Cooperative Proposal Targets Local Incomes',
    )
    assert village.matched is True  # // pragma: allowlist secret
    assert village.reason == 'strong_positive'

    tasting = match_post('Stenroth Workers Cooperative Barley Wine. 10%. Lovely!')
    assert tasting.matched is False
    assert tasting.reason == 'hard_negative'

    pub = match_post('My new local pub is a gem. It is a cooperative, and the beer is local.')
    assert pub.matched is True  # // pragma: allowlist secret
    assert pub.reason == 'strong_positive'

    drops = [
        'The cooperative music store board game ships Friday.',
        'The village cooperative housing association opened a new block.',
        'The village cooperative board game ships Friday.',
        'Housing cooperatives are ready to deliver affordable homes.',
        'The worker-owned electric co-op posted a new rate notice.',
        'CosyAI: Cooperative Self-Hosting',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_feed_audit_2026_12_27() -> None:
    garden = match_post(
        'The Garden Cooperative are taking a break to rest and recharge '
        'before we resume operations in the new year and continue expanding.',
        alt_text='The co-op members pose for a photo at the Garden of Earthly Delights Gala',
    )
    assert garden.matched is True  # // pragma: allowlist secret
    assert garden.reason == 'strong_positive'

    ravenna = match_post(
        'Cooperative vere a Ravenna? Art. 45 Costituzione, puntata 17. '
        'Mutualità vera o etichetta senza mutualità?'
    )
    assert ravenna.matched is True  # // pragma: allowlist secret
    assert ravenna.reason == 'strong_positive'

    daydream = match_post(
        'Having intrusive thoughts about dropping out of the tech industry, '
        'trying to get a hold of some old abandoned factory in a city somewhere, '
        'and turning it into a hydroponic farming cooperative'
    )
    assert daydream.matched is False
    assert daydream.reason == 'hard_negative'

    mandate = match_post(
        'The corporate structure and private equity should be illegal. '
        'All businesses that employ more than 50 people should be required '
        'to be organized as worker cooperatives!'
    )
    assert mandate.matched is False
    assert mandate.reason == 'hard_negative'

    grocery = match_post(
        'Now is a great time to check out your local grocery co-op. '
        'A co-op will not gouge because it is not-for-profit.'
    )
    assert grocery.matched is True  # // pragma: allowlist secret
    assert grocery.reason == 'strong_positive'

    farm = match_post('The hydroponic farming cooperative opened a second greenhouse this spring.')
    assert farm.matched is True  # // pragma: allowlist secret
    assert farm.reason == 'strong_positive'

    drops = [
        'The garden cooperative board game ships Friday.',
        'Housing cooperatives are ready to deliver affordable homes.',
        'The worker-owned electric co-op posted a new rate notice.',
        'CosyAI: Cooperative Self-Hosting',
        'Stenroth Workers Cooperative Barley Wine. 10%. Lovely!',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_feed_audit_2026_12_28() -> None:
    solar = match_post(
        'Leading a Neighbors Solar Co-op\n\n'
        'A solar co-op is a group of neighbors who team up to learn together '
        'and support each other throughout the process of going solar.',
        alt_text=(
            'Leading a Neighbors Solar Co-op A solar co-op is a group of neighbors '
            'who team up to learn together and support each other throughout the '
            'process of going solar.'
        ),
    )
    assert solar.matched is True  # // pragma: allowlist secret
    assert solar.reason == 'strong_positive'

    hydro = match_post(
        'Baglung hydropower co connected to national grid\n\n'
        'The Girdindikhola Hydropower Cooperative in Baglung, Bardigaad '
        'Municipality has been...'
    )
    assert hydro.matched is True  # // pragma: allowlist secret
    assert hydro.reason == 'strong_positive'

    health = match_post(
        'Form a cooperative to provide health insurance at a local level '
        'and start with maternity care.'
    )
    assert health.matched is True  # // pragma: allowlist secret
    assert health.reason == 'strong_positive'

    drops = [
        'The neighbors solar co-op board game ships Friday.',
        'The neighbors solar co-op share offer opened Friday.',
        'The hydropower cooperative board game ships Friday.',
        'Housing cooperatives are ready to deliver affordable homes.',
        'The worker-owned electric co-op posted a new rate notice.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Buy shares in our solar co-op. The offer closes Friday.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_feed_audit_2026_12_29() -> None:
    tiers = match_post(
        'Les tiers-lieux nourriciers | Coopérative Tiers-Lieux '
        'https://coop.tierslieux.net/document/'
        'les-tiers-lieux-nourriciers-une-reappropriation-citoyenne-de-lalimentation/'
    )
    assert tiers.matched is True  # // pragma: allowlist secret
    assert tiers.reason == 'strong_positive'

    ai_coop = match_post(
        'What happens when people share control of smart tools instead of '
        'letting big tech run everything? Here is what joining an AI '
        'cooperative teaches us.',
        alt_text='Lessons Learned From Joining an AI Cooperative',
    )
    assert ai_coop.matched is True  # // pragma: allowlist secret
    assert ai_coop.reason == 'strong_positive'

    tech = match_post(
        'The fomo is strong this year.',
        alt_text=(
            'There’s also a tech coops assembly and a meetup happening today, '
            'if you’re interested in cooperative ways of working in tech.'
        ),
    )
    assert tech.matched is True  # // pragma: allowlist secret
    assert tech.reason == 'strong_positive'

    software = match_post(
        'The cooperative software network added record types for shared '
        'configurations, governance constitutions, and bundled blueprints.'
    )
    assert software.matched is True  # // pragma: allowlist secret
    assert software.reason == 'strong_positive'

    robo = match_post(
        'Robo Co-opと韓国AIWORKXが協力、包摂的なAI人材育成を目指す\n\n'
        'Robo Co-opと韓国のAIWORKXがMOUを締結。多様な背景を持つ人々に'
        'AI教育と雇用機会を提供する。'
    )
    assert robo.matched is True  # // pragma: allowlist secret
    assert robo.reason == 'strong_positive'

    harvest = match_post(
        'The author proposes subscriptions that pay farmers before the '
        'harvest, run through a cooperative.',
        alt_text='The Case for Micro Harvest',
    )
    assert harvest.matched is True  # // pragma: allowlist secret
    assert harvest.reason == 'strong_positive'

    grocery = match_post('The neighborhood food co-op opened a second store.')
    assert grocery.matched is True  # // pragma: allowlist secret

    drops = [
        (
            'They should look at what the rural co-ops are doing for examples '
            'of serving communities with reliable, affordable power. The '
            'non-profit cooperative model is quite impressive, and gives back '
            'to the communities it serves.'
        ),
        (
            'In 2027, we bring FIVE new programs: TECH LAB™: tech together '
            'AI ACADEMY™: responsible AI FOOD CO-OP™: food & skills '
            'INCOME LAB™: skills into income'
        ),
        'The AI cooperative board game ships Friday.',
        'The tech co-op board game ships Friday.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Housing cooperatives are ready to deliver affordable homes.',
        'Buy shares in our solar co-op. The offer closes Friday.',
    ]
    for text in drops:
        result = match_post(text)
        assert result.matched is False, text


def test_feed_audit_2026_12_30() -> None:
    member = match_post(
        'Anyone else on Subvert? It is a music platform similar to Bandcamp '
        'but it is a completely member owned co-op.'
    )
    assert member.matched is True  # // pragma: allowlist secret
    assert member.reason == 'strong_positive'

    author = match_post(
        'Liminal Fiction, a publishing/author co-op that I have spent some time with.'
    )
    assert author.matched is True  # // pragma: allowlist secret
    assert author.reason == 'strong_positive'

    fishermen = match_post(
        "The Norway House Fishermen's Co-op filed a proposed class-action lawsuit."
    )
    assert fishermen.matched is True  # // pragma: allowlist secret
    assert fishermen.reason == 'strong_positive'

    vinicole = match_post(
        "La Fruitière Vinicole d'Arbois est l'une des pionnières "
        'de la coopérative vinicole de France.'
    )
    assert vinicole.matched is True  # // pragma: allowlist secret
    assert vinicole.reason == 'strong_positive'

    hashed = match_post(
        'La consigne, ça s’en va et ça revient.',
        alt_text='Nouvelle sur ce réseau fédéré, notre #coopérative a besoin de relais.',
    )
    assert hashed.matched is True  # // pragma: allowlist secret
    assert hashed.reason == 'strong_positive'

    mall = match_post(
        'The Artist Co-Op was formerly called Atelier. Located at the '
        'Paseo Herencia Mall. Enter by Gusto and walk straight back.'
    )
    assert mall.matched is False
    assert mall.reason == 'hard_negative'

    pitch = match_post(
        'Silicon Based Life Consultancy explores emerging tech so you get '
        'access to top tools at the lowest cost. Join our cooperative community.'
    )
    assert pitch.matched is False
    assert pitch.reason == 'hard_negative'

    gallery = match_post('The Artist Co-Op is showing new prints this Saturday.')
    assert gallery.matched is True  # // pragma: allowlist secret

    meeting = match_post('Join our cooperative community for the member meeting on Tuesday.')
    assert meeting.matched is True  # // pragma: allowlist secret

    precision = [
        'The member owned co-op board game ships Friday.',
        "The fishermen's co-op board game ships Friday.",
        'Anyone want to do an author Co-op and buy Ingram?',
        'Housing cooperatives are ready to deliver affordable homes.',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Buy shares in our solar co-op. The offer closes Friday.',
    ]
    for text in precision:
        result = match_post(text)
        assert result.matched is False, text


def test_feed_audit_2026_12_31() -> None:
    sacco = match_post(
        'Selon RNA, la 33e assemblée générale d’Umwalimu SACCO recommande '
        'que trois membres garantissent le crédit demandé par un enseignant. '
        'La coopérative maintient cette règle.'
    )
    assert sacco.matched is True  # // pragma: allowlist secret
    assert sacco.reason == 'strong_positive'

    agri = match_post(
        'Legacy agri co-ops and Country Partners have officially voted to merge, '
        'creating a larger and more resilient cooperative.'
    )
    assert agri.matched is True  # // pragma: allowlist secret
    assert agri.reason == 'strong_positive'

    agri_hash = match_post(
        '"The new co-op will have 35 locations and 438 full-time employees"',
        alt_text=(
            'The memberships of agri #coops Country Partners and Legacy, both '
            'based in Nebraska, USA, voted on 18 December in favour of a merger.'
        ),
    )
    assert agri_hash.matched is True  # // pragma: allowlist secret

    dairy = match_post(
        'A government-supported dairy development project enabled a cooperative '
        'in Nueva Ecija to process and distribute milk products.'
    )
    assert dairy.matched is True  # // pragma: allowlist secret

    development = match_post(
        'This is prime time for cooperative development and employee ownership.'
    )
    assert development.matched is True  # // pragma: allowlist secret

    legacoop = match_post(
        'Sul fronte dei bilanci, il 24% delle cooperative prevede di chiudere in pareggio.',
        alt_text='Legacoop Romagna: il 63% delle cooperative in utile nel 2026.',
    )
    assert legacoop.matched is True  # // pragma: allowlist secret

    migros = match_post(
        'Une seule coopérative pour remplacer dix structures régionales: Migros.',
        alt_text='Migros veut tout changer, mais ses coopérateurs auront le dernier mot',
    )
    assert migros.matched is True  # // pragma: allowlist secret

    lender = match_post('New York cooperative lends up to $20,000 without requiring collateral')
    assert lender.matched is True  # // pragma: allowlist secret

    planned = match_post(
        'Rural women are forming collectives to improve their livelihoods.',
        alt_text=(
            'The planned cooperative would support joint advocacy, shared learning, '
            'and exploration of funding opportunities for shared irrigation.'
        ),
    )
    assert planned.matched is True  # // pragma: allowlist secret

    bikes = match_post(
        'Genève met fin à vingt ans de collaboration pour la fourrière à vélos, '
        'sans explication. La décision suscite l’incompréhension au sein de la coopérative.'
    )
    assert bikes.matched is True  # // pragma: allowlist secret

    mutuals = match_post('2026 in review: Headlines from the world of co-ops and mutuals')
    assert mutuals.matched is True  # // pragma: allowlist secret

    bicycle = match_post('A Youth Build-A-Bike session at Bridge City Bicycle Co-op.')
    assert bicycle.matched is True  # // pragma: allowlist secret

    cwmpas = match_post(
        'End of year Q&A: Bethan Webber',
        alt_text='chief executive of Welsh co-op development agency Cwmpas',
    )
    assert cwmpas.matched is True  # // pragma: allowlist secret

    wholesale = match_post(
        'Start your unincorporated association or co-op in 2027 and buy food '
        'wholesale direct at a discount!'
    )
    assert wholesale.matched is True  # // pragma: allowlist secret

    neighbors = match_post('But you/neighbors can be a co-op!')
    assert neighbors.matched is True  # // pragma: allowlist secret

    precision = [
        'The agri co-op board game ships Friday.',
        'The bicycle co-op board game ships Friday.',
        'The planned housing cooperative opens next year.',
        'We’ll be playing songs at a benefit for a co-op preschool in Burbank.',
        'Just nipping to the co-op. Anyone want anything?',
        'The rural electric co-op is raising the kilowatt rate this winter.',
        'Housing cooperatives are ready to deliver affordable homes.',
    ]
    for text in precision:
        result = match_post(text)
        assert result.matched is False, text
