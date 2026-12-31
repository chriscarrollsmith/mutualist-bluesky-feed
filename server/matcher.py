"""Mutualist post matcher.

Keeps posts about durable institutions people can use while firms and states
still dominate: mutual credit, possession, cooperatives, commons, assemblies,
and confederations. Proudhonian and left-market traditions are the core.
Bookchin, libertarian municipalism, and democratic confederalism are in scope
when the post is about those institutions. Contract and assembly both belong.
Kropotkin stays for mutual aid and the federated commune.

Rejects common false positives:
- Anarcho-capitalism / right-"libertarian" market fundamentalism
- Chaos / entertainment uses of "anarchy" without political content
- Crypto/Web3 "decentralized" jargon without mutualist values
- Bare ambiguous terms without institutional context
- Bare mutual aid and charity
- Personal fundraising / extractive money asks
- Fandom, roleplay, and adult social-club invites that only name an ideology
- Offensive violence, martyrdom, and armed-struggle celebration
  (defiance and non-violent resistance may still keep)
- State-socialist calls to socialize all housing, even when Proudhon is
  named only as the foil (occupancy-and-use, possession, mutual credit,
  and Kropotkin on the federated commune still keep)

Recall without keywords comes from author allowlists and from soft author
priors. A prior is three decision-model keeps and no rejections in the window;
regex matches do not earn one. Author blocklists drop an account even when the
text would otherwise keep. When a decision model is enabled, it keep/rejects every candidate that
passes this floor (see ``server/decider.py``). Bare ambiguous terms stay
dropped unless a soft prior lets them through to that filter. A second lane
rescues posts the core floor drops when they name cohousing or a housing
co-op, a repair cafe, a tool library, a community fridge, or commoning.
That lane runs only while a decider is active, and it fails closed otherwise.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

from server.decider import (
    KEEP_PREFIX,
    REJECT_PREFIX,
    UNSCORED_PREFIX,
    DecisionBackend,
    SpiritDecision,
    get_default_decider,
)
from server.post_images import image_data_urls
from server.topic_entities import TopicEntities, default_topic_entities


@dataclass(frozen=True)
class MatchResult:
    matched: bool
    reason: str


# Phrases that almost always mean an in-scope institution.
_STRONG_POSITIVE = re.compile(
    r"""
    (?:
        \#mutualism\b
      | \#mutualist\b
      | \#agorism\b
      | \bmutualism\b
      | \bmutualists?\b
      | \bproudhon\b
      | proudhonian
      | josiah\s+warren
      | benjamin\s+tucker
      | william\s+b\.?\s+greene
      | dyer\s+lum
      | kevin\s+carson
      | \bkropotkin\b
      | center\s+for\s+a\s+stateless\s+society
      | \bc4ss\b
      | occupancy[\s-]and[\s-]use
      | possession\s+(?:not|vs\.?|versus)\s+property
      | property\s+is\s+theft
      | mutual\s+credit
      | free\s+bank(?:ing|s)?
      | people'?s\s+bank
      | cost\s+the\s+limit\s+of\s+price
      | equitable\s+commerce
      | \bagorism\b
      | \bagorists?\b
      | left[\s-]?wing\s+market\s+anarch
      | market\s+anarchis(?:m|t)s?
      | free[\s-]market\s+anti[\s-]?capital
      | anti[\s-]?capitalist\s+free[\s-]market
      | mutualist\s+economics?
      | \bbookchin\b
      | libertarian\s+municipalism
      | democratic\s+confederalism
      | municipal\s+assembl(?:y|ies)
      | neighborhood\s+assembl(?:y|ies)
      | community\s+land\s+trusts?
      | \btime[\s-]?banks?\b
      | worker(?:s['’]?|['’]s)?\s+cooperatives?\b
      | worker(?:s['’]?|['’]s)?\s+co[\s-]?ops?\b
      | platform\s+cooperatives?\b
      | (?<![\w-])platform\s+co[\s-]?ops?\b(?!\s+(?:puzzle|game|games|mode|gameplay)\b)
      | \bplatformco-?ops?\b
      | (?:soft|sott)ware\s+co[\s-]?(?:operatives?|ops?)\b
      | faire\s+(?:vos|ses|mes)\s+courses.{0,80}coop[eé]rative\b
      | coop[eé]rative\s+qui\s+r[eé]habilite\s+des\s+appartements\b
      | food\s+co[\s-]?(?:operatives?|ops?)\b
      | grocery\s+co[\s-]?(?:operatives?|ops?)\b
      | non[\s-]?profit\s+co[\s-]?(?:operatives?|ops?)\b
      | \bco-?operative\s+charters?\b(?!\s+(?:schools?|academ(?:y|ies)|campus)\b)
      | worker[\s-]owned\s+co[\s-]?(?:operatives?|ops?)\b
      | farming(?:\s+\w+){0,1}\s+cooperatives?\b
      | coop[eé]ratives?\s+agricoles?\b
      | loomio\s+co[\s-]?(?:operatives?|ops?)\b
      | (?:became|become)\s+(?:a\s+)?homeowners?\s+at\s+
        (?:[\w'’-]+\s+){0,5}co[\s-]?ops?\b
      | volunteer\s+labou?r\s+shifts?.{0,80}co[\s-]?ops?\b
      | coop[eé]ratives?.{0,60}conseil\s+d['’]administration
      | community\s+currenc(?:y|ies)
      | \bmondragon\b
      | farmer\s+cooperatives?\b
      | processing\s+cooperatives?\b
      | bookshop\s+co-?operatives?\b
      | (?<!social\s)media\s+co-?ops?\b
      | artists?\s+cooperative\s+galler(?:y|ies)\b
      | co-?op\s+art\s+galler(?:y|ies)\b
      | cooperative\s+umbrella\s+orgs?\b
      | non[\s-]?profit/co-?operatives?\b
      | co-?op\s+of\s+(?:[\w'’-]+\s+){0,6}family\s+farms\b
      | co-?op\s+movement\b
      | co-?operativeheritage\.coop\b
      | cooperative\s+newsrooms?\b
      | coop[eé]rative.{0,160}vente\s+de\s+livres
      | co-?op\s+of\s+(?:[\w'’-]+\s+){0,6}dairies\b
      | coop[eé]rative\s+pour\s+seniors\b
      | cooperativ[ae]\s+di\s+comunit[aà]\b
      | cave\s+coop[eé]rative\b
      | co-?ops?\b.{0,40}\bpay\s+to\s+be\s+a\s+members?\b
      | entreprises\s+s['’]unissent\s+en\s+coop[eé]rative\b
      | co-?op\s+owned\s+by\s+(?:[\w'’-]+\s+){0,8}dairy\s+farms\b
      | co-?operatives\s+uk\b
      | \bcws\b
      | co-?operative\s+home\s+magazine\b
      | librairie\s+coop[eé]rative\b
      | voting\s+members?\s+of\s+the\s+cooperative\b
      | \bfarms?\s+cooperatives?\s+opens?\b
      | coop[eé]rative\s+ouvri[eè]re\b
      | autog[eè]rent\s+leur\s+usine\b
      | network\s+of\s+co-?ops\b
      | worker-owners?\b
      | co-?op\s+platforms?\b(?!\s+(?:game|games|shooter|fighter)\b)
      | \bbaugemeinschaft\b
      | co-?ops?\s+that\s+pays?\s+fair\s+wages\b
      | socially\s+responsible\s+cooperative\s+business\b
      | solar\s+co-?ops?\b.{0,160}\bbulk[\s-]purchase
      | community\s+co-?ops?\b
      | member[\s-]owned['"’]?\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?ops?\b.{0,80}\bmember\s+dues\b
      | co-?op\b.{0,180}\bfamily\s+dairy\s+farms\b
      | energy\s+services\s+co-?op\b
      | co-?op\s+operating\s+in\s+the\s+red\b
      | co-?op\s+build\s+a\s+stronger\s+financial\s+foundation\b
      | ace\s+hardware\s+is\s+a\s+co-?op\b
      | rehearsal\s+co-?op\s+\(wvrc\)
      | co-?op\s+member\s+with\s+a\s+monthly\s+subscription\b
      | food\s+hub\s+cooperatives?\b
      | savings\s+and\s+credit\s+cooperative\b
      | farmer[\s-]owned\s+co[\s-]?(?:operative|op)s?\b
      | press\s+cooperatives?\b
      | publishing\s+cooperatives?\b
      | reprise\s+en\s+coop[eé]rative\b
      | pr[eé]sident\s+de\s+la\s+coop[eé]rative\b
      | direct(?:eur|rice)\s+g[eé]n[eé]ral(?:e)?\s+de\s+la\s+coop[eé]rative\b
        (?!\s+(?:de\s+)?(?:logements?|habitations?|jeu|jeux|games?|cr[eé]dits?)\b)
      | cooperative\s+equity\b
      | cooperative\s+community\s+planned\b
      | bring\s+cooperative\s+practice\b
      | coop[eé]rative\s+qui\s+r[eé]fl[eé]chit\b
      | coop[eé]rative\s+a\s+rachet[eé]\b
      | osservatorio\s+regionale\s+sulla\s+cooperazione\b
      | cooperative\s+model\s+help\s+university\b
      | coop[eé]rative\s+d['’]habitation\b
      | \blocal\s+pub\b.{0,80}\bcooperative\b
      | started\s+a\s+co-?op\b(?!\s+(?:game|server|mode|campaign|run|session|night|playthrough)\b)
      | co-?ops?\s+(?:or|and)\s+other\s+democratic\b
      | forged\s+in\s+co-?op\s+principles
      | build\s+\w+\s+as\s+a\s+co-?op\b
      | community\s+co-?operatives?\b
      | community\s+solar\s+co-?ops?\b
      | community\s+solar\s+co-?operatives?\b
      | co-?op\s+shifts?\b(?!\s+(?:to|into|toward|towards)\b)
      | co-?op\b.{0,200}member-governed
      | member-governed.{0,200}co-?op\b
      | co-?op\b.{0,120}pooling\s+saved
      | pooling\s+saved.{0,120}co-?op\b
      | co-?op\s+emerging\b
      | alliance\s+coop[eé]rative\s+internationale
      | coop[eé]rative\s+fonci[eè]re
      | titre\s+participatif
      | collectively\s+own\b.{0,80}\b(?:tools|booking)
      | planned\s+as\s+a\s+cooperative\s+community
      | cooperative\s+software\s+initiative
      | join\s+our\s+co-?op\b(?!\s+game\b)
      | cooperative\s+gets\s+set\s+up
      | really\s*(?:\(\s*)?really[!)]*\s+free\s+markets?\b(?!\s+archive\b)
      | fishing\s+boat\s+cooperatives?\b
      | weaving\s+cooperatives?\b
      | franconian\s+cooperatives?\b
      | wine\s+co-?operatives?\b(?!\s+(?:game|games|board|mode|expansion)\b)
      | oldest\s+continuing\s+co-?ops?\b
      | save\s+our\s+co-?ops?\b
      | multi-stakeholder\s+co-?operatives?\b
      | owned\s+by\s+the\s+taxi\s+drivers\b
      | run\s+their\s+own\s+co-?op\b
      | customer-owned\s+co-?ops?\b
      | co-?op\s+wind\s?farms?\b
      | cooperative\s+wholesale\s+society\b
      | loose\s+co-?op\b
      | form\s+a\s+co-?op\b(?!\s+(?:team|party|lobby|group|mode|game)\b)
      | cooperative\s+movements?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+villages?\b
      | artists?\s+cooperatives?\b
      | computer\s+cooperatives?\b
      | credit\s+cooperative\s+societ(?:y|ies)\b
      | journalist-owned\s+cooperatives?\b
      | \bconfcooperative\b
      | cooperative\s+roots\b
      | world\s+cooperative\s+monitor\b
      | lieu\s+de\s+vie\s+de\s+la\s+coop
      | repaired\s+at\s+(?:[\w'’-]+\s+){0,6}co-?ops?\b
      | \brepaircafe\b.{0,200}\bco-?ops?\b
      | \bco-?ops?\b.{0,200}\brepaircafe\b
      | clay\s+co-?ops?\b
      | co-?op\s+city\b.{0,180}\bboard\s+meeting\b
      | right-to-use\s+model\b
      | textile\s+cooperatives?\b
      | childcare\s+cooperatives?\b
      | child[\s-]care\s+cooperatives?\b
      | coop[eé]rative\s+citoyenne\b
      | \bis\s+a\s+cooperative\s+speciali[sz]ing\b
      | indivisible\s+reserves\b
      | cooperative\s+farming\s+and\s+light\s+industry\b
      | statut\s+de\s+coop[eé]rative\b
      | cooperative\s+member\s+fees\b
      | rebuilt\s+as\s+a\s+co-?op\b
      | co-?op\s+within\s+a\s+co-?op\b
      | milk\s+pooling\b
      | dairy\s+cooperatives?\b
      | a\s+co-?op\s+since\s+\d{4}\b
      | co-?op\s+superstores?\b
      | now\s+a\s+public\s+co-?op\b
      | cooperative\s+preschools?\b
      | cooperative.{0,80}mobile\s+shops?\b
      | agricultural\s+cooperatives?\b
      | coop[eé]rative\s+d['’]artistes\b
      | founded\s+a\s+cooperative\b(?!\s+(?:game|board)\b)
      | cooperative\s+sociali\b
      | senza\s+cooperative\b
      | cooperative\s+cure\s+for\s+capitalism\b
      | growers['’]?\s+co-?ops?\b
      | wind\s+turbine\s+co-?ops?\b
      | co-?op\s+music\s+services?\b
      | cooperative\s+digital\s+music\s+platforms?\b
      | olive\s+oil\s+cooperatives?\b
      | news\s+cooperatives?\b
      | cooperative\s+grocery\s+stores?\b
      | cooperative\s+economics\b
      | coffee\s+cooperatives?\b
      | joined\s+(?:a|the|this|our|their)\s+cooperatives?\b
      | health\s+insurance\s+cooperatives?\b
      | doula\s+cooperatives?\b
      | milk\s+suppliers\s+cooperatives?\b
      | forestry\s+co[\s-]?(?:operatives?|ops?)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | natural\s+foods\s+co[\s-]?ops?\b
      | solar\s+co-?ops?\b.{0,200}\bgroup[\s-]purchasing
      | energieco[oö]peraties?\b
      | filmmakers?\s+co-?ops?\b
      | the\s+[A-Za-z]+\s+cooperative,\s+opens\b
      | coop[eé]rative\s+des\s+techniciens\b
      | cooperative\s+bulk\s+handling\b
      | financial\s+cooperatives?\b
      | our\s+little\s+cooperative\b(?!\s+(?:game|games|mode|gameplay|campaign)\b)
      | co-?op\s+conversations?\b
      | notre\s+\#?coop[eé]rative\b
      | leftist\s+co-?ops?\b
      | \bsolarcoop\b
      | soci[eé]t[eé]\s+coop[eé]rative\s+photovolta
      | solaire\s+citoyen.{0,80}coop[eé]rative
      | farmers\s+in\s+a\s+cooperative.{0,160}grocery\s+store
      | cooperative\s+owned\s+by\s+its\s+farmers\b
      | publishing\s+co-?ops?\b(?!\s+(?:program|internship|placement|job|position)\b)
      | fertili[sz]er\s+co-?ops?\b
      | \bour\s+developer\s+co-?ops?\b
      | credit\s+unions?.{0,80}(?:cooperative\s+models?|mutual\s+or\s+cooperative)\b
      | founded\s+the\s+cooperative\s+community\b
      | agriculture\s+cooperatives?\b
      | not-for-profit\s+cooperatives?\b
      | our\s+cooperative\s+model\b(?!\s+(?:of\s+)?(?:play|gameplay|game|gaming)\b)
      | \bartisans\s+cooperatives?\b
      | \bartisans?['’]s?\s+cooperatives?\b
      | \bartisans?['’]?s?\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \balmond\s+cooperatives?\b
      | cooperative\s+of\s+farm\s+business\s+owners\b
      | community\s+enterprises?\s+co(?:-?ops?|operatives?)\b
      | coop[eé]rative.{0,220}[eé]co-r[eé]novation
      | writer[\s-]owned\s+cooperatives?\b
      | coffee\s+shop\s+is\s+a\s+co-?op\b
      | \bco\s+op\s+site\b
      | worker[\s-]owned\s+(?!electric\b|utility\b|rural\b)\w+\s+cooperatives?\b
      | \bgroup\s+health\s+cooperative\b
      | \btechnology\s+freedom\s+cooperative\b
      | \bcooperative\s+banking\b
      | became\s+a\s+co-?op\b(?!\s+(?:game|mode|server|session)\b)
      | artists?\s+co-?ops?\b
      | \bfarmer\s+co-?ops?\b
      | joining\s+a\s+solar\s+co-?op\b
      | worker[\s-]owned\s+newsrooms?\b
      | worker[\s-]owned\s+media\s+leaders\b
      | squatters?['’]?\s+cooperatives?\b
      | \bfontstand\s+cooperative\b
      | \bfan\s+cooperatives?\b(?!\s+(?:game|games|board|mode)\b)
      | \bsupporter\s+cooperatives?\b
      | cooperative\s+business\b.{0,200}\bfarmers\s+who\s+own\b
      | art\s+cooperative\s+galler(?:y|ies)\b
      | start\s+a\s+\#?cooperatives?\b(?!\s+(?:game|games|board|mode|server|campaign)\b)
      | co-?operative\s+principles\b(?!\s+of\s+(?:play|gameplay|games?|the\s+game)\b)
      | collectively\s+buy\b.{0,160}\bco-?ops?\b
      | put\s+together\s+a\s+co-?op\b(?!\s+(?:game|games|team|server|mode)\b)
      | co-?operative\s+global\s+music\b
      | cooperative\s+\#?filmfestivals?\b
      | \bcooperative\s+of\b(?:\s+[\w,'’-]+){0,8}\s+
        (?:photographers?|writers?|artists?|editors?|journalists?|musicians?|filmmakers?|farmers?)\b
        (?!\s+(?:board[\s-]games?|(?:board\s+)?games?|mode|gameplay)\b)
      | \bco-?ops?\s+of\b(?:\s+[\w,]+){0,8}\s+
        (?:photographers?|writers?|artists?|editors?|journalists?|musicians?)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | buying\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | resident-owned\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|apartments?|listings?)\b)
      | coop[eé]ratives?\b.{0,180}\b(?:bl[eé]\s+tendre|boulangeries|boulang[eè]re)\b
      | \b(?:bl[eé]\s+tendre|boulangeries|boulang[eè]re)\b.{0,180}\bcoop[eé]ratives?\b
      | coop[eé]rative\s+maritime\b
      | coop[eé]ratives?\s+d['’]activit[eé]s?\s+et\s+d['’]emplois?\b
      | coop[eé]ratives?\s+de\s+transformation\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logements?|cr[eé]dits?|habitations?)\b)
      | producteurs\s+laitiers\b.{0,220}\bcoop[eé]ratives?\b
      | coop[eé]ratives?\b.{0,80}\bagrial\b
      | \bagrial\b.{0,120}\bcoop[eé]ratives?\b
      | cooperative\s+milk\s+marketing\s+federations?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | associ[eé]e?s?\s+de\s+la\s+cae\b
      | renewable\s+energy\s+cooperatives?\b
      | \blongo\s+ma[iï]\b
      | wine\s+producers?\s+and\s+cooperatives?\b
      | grower(?:s['’]?|['’]s)\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+musician\s+workerspaces?\b
      | cooperative\s+banks?\s+established\s+by\s+farmers\b
      | \#wineco-?operatives?\b
      | cooperative\s+grain\s+warehouses?\b
      | our\s+cooperative\s+community\b
        (?!\s+(?:of\s+)?(?:play|gameplay|games?|gaming|players?|server)\b)
      | territorio\s+colectivo\b
      | coop[eé]rative\s+[aà]\s+but\s+non[\s-]?lucratif\b
      | cooperative\s+publishing\b(?!\s+(?:game|games|board|mode)\b)
      | join\s+the\s+co-?op\s+at\s+subvert\.fm\b
      | subvert\.fm\b.{0,240}\bmember\s+of\s+(?:this\s+)?co-?ops?\b
      | \bmember\s+of\s+(?:this\s+)?co-?ops?\b.{0,240}subvert\.fm\b
      | subvert\.fm\b.{0,240}\bco-?op\s+members?\b
      | \bco-?op\s+members?\b.{0,240}subvert\.fm\b
      | ace\s+hardware\s+cooperatives?\b
      | workshop\s+cooperatives?\b
        (?!\s+(?:game|games|board|mode|gameplay|agreement)\b)
      | la\s+coop[eé]rative\s+de\s+
        (?!(?:jeu|jeux|games?|cr[eé]dits?|logement)\b)
      | \bcooperative\s+inc\b
      | marketing\s+cooperatives?\b(?!\s+(?:game|games|board|mode)\b)
      | industrial\s+cooperatives?\b
      | processing\s+co-?ops?\b(?!\s+(?:game|games|mode|gameplay)\b)
      | neighborhood\s+farm\s+co-?ops?\b
      | cooperative\s+news\s+outlets?\b
      | cooperative\s+news\s+organi[sz]ations?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+music\s+platforms?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+music\s+stores?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bnew\s+(?!games?\b|school\b|engineering\b|internship\b|electric\b|utility\b|rural\b)
        [\w'’-]+\s+co-?ops?\s+opened\b
        (?!\s+(?:a\s+)?(?:new\s+)?(?:(?:board\s+)?games?|mode|gameplay|server|beta)\b)
      | coop[eé]rative\s+radiophonique\b
      | coop[eé]rative\s+laiti[eè]res?\b
      | mod[eè]le\s+de\s+la\s+coop[eé]rative\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | transform[eé]e\s+en\s+coop[eé]rative\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | subvert\.fm\s+cooperatives?\b
      | international\s+cooperative\s+alliance\b
      | cooperative\s+power\b.{0,200}\b(?:non[\s-]?profit|energy\s+model)\b
      | cranberry\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | grower[\s-]owned\s+co[\s-]?(?:operative|op)s?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+agriculture\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bof\s+cooperative\s+business\b(?!\s+agreements?\b)
      | mushroom\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?op\s+studio\s+development\b.{0,240}(?:cooperatives?\b|worker-?led\b)
      | (?:cooperatives?\b|worker-?led\b).{0,240}co-?op\s+studio\s+development\b
      | (?<!martial\s)arts\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | filmmaking\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | filmmaking\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | (?<!social\s)media\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | inference[\s-]cooperatives?\b
      | artists?(?:['’]s?|s['’])?\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | (?<!parts\s)(?<!part\s)(?<!investir\s)(?<!sociales\s)
        pour\s+la\s+coop[eé]rative\b
        (?!\s+de\s+(?:jeu|jeux|games?|cr[eé]dits?|logement)\b)
      | coop[eé]ratives?\s+de\s+sant[eé]\b
      | through\s+a\s+cooperative\s+lens\b
      | delaying\s+grape\s+payments\b.{0,200}cooperatives?\b
      | cooperatives?\b.{0,200}delaying\s+grape\s+payments\b
      | ocean\s+spray\s+cooperatives?\b
      | pari\s+de\s+la\s+coop[eé]rative\b
        (?!\s+de\s+(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | cooperative\s+non[\s-]?profits?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|housing|agreements?)\b)
      | cooperative\s+art\s+galler(?:y|ies)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | farmers?(?:['’]s|s['’])?\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|electric|utility)\b)
      | kubsitu\s+cooperatives?\b
      | alternative\s+coop[eé]ratives?\b
        (?!\s+(?:au\s+)?(?:jeu|jeux|games?)\b)
      | soci[eé]t[eé]\s+coop[eé]ratives?\b
        (?!\s+(?:de\s+|d['’])?(?:cr[eé]dits?|logements?|jeu|jeux|habitations?|hlm)\b)
      | cooperative\s+galler(?:y|ies)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+farming\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|simulators?|sims?|community)\b)
      | lend(?:ing)?\b.{0,100}\ba\s+cooperatives?\b.{0,80}\blends?\b
      | cooperative\s+committee\s+meetings?\b.{0,200}\bbookshops?\b
      | coop[eé]ratives?\b.{0,180}\bvignerons?\b
      | vignerons?\b.{0,180}\bcoop[eé]ratives?\b
      | cooperative\s+ownership\b
        (?!\s+of\s+(?:housing|(?:the\s+)?games?)\b)
      | self[\s-]managed\s+cooperative\s+enterprises?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bcooperation\s+jackson\b
      | \bconserve\s+italia\b
      | produttori\b.{0,80}\battraverso\b.{0,40}\bcooperative\b
      | cooperative\s+marchigiane\b
        (?!\s+(?:di\s+)?(?:gioco|giochi|games?|abitazion[ei])\b)
      | co-?op\s+(?:community\s+)?radios?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | community[\s-]owned\s+cooperatives?\b
        (?!\s+(?:housing|apartments?|(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+sector\b
        (?!\s+of\s+(?:the\s+)?(?:games?|gaming)\b)
      | creating\s+cooperatives\b
        (?!\s+
          (?:for\s+(?:\w+\s+){0,3})?
          (?:housing|(?:board\s+)?games?|mode|gameplay)\b
        )
      | women'?s\s+cooperatives?\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay|breeding|learning)\b)
      | co-?ops?(?:['’]s)?\s+governance\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+enterprises\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | union\s+cooperatives\s+council\b
      | worker/consumer\b.{0,40}\bco-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | worker\s+or\s+consumer\s+cooperatives?\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay|electric|utility)\b)
      | all[\s-]women\s+cooperatives?\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay|breeding|learning)\b)
      | print\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | hosting\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | coop[eé]rative\s+bio\b
        (?!\s+(?:jeu|jeux|games?|logement|cr[eé]dits?|habitations?)\b)
      | worker-members?\s+co(?:operatives?|[\s-]?ops?)\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay|electric|utility)\b)
      | co-?operatives?\b.{0,40}\bad-free\s+social\s+networks?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?operatives?\b.{0,80}\bhas\s+launched\b.{0,80}\bsocial\s+networks?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | solar\s+co-?ops?\b
        (?!\s+(?:shares?|(?:board\s+)?games?|mode|gameplay)\b)
        .{0,180}\b(?:solaris(?:e|ing|es)|people-powered)\b
      | tea\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?ops?\s+owned\s+by\s+(?:its|their)\s+
        (?:writers|artists|workers|members|farmers|musicians|journalists|photographers|editors)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?ops?\s+of\s+(?:about\s+)?[\d,]{3,}\s+farms?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | (?<!housing\s)(?<!student\s)(?<!electric\s)(?<!utility\s)
        cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
        .{0,90}\bopened\b.{0,50}\bgrocery\s+stores?\b
      | coop[eé]ratives?\s+«\s*
        (?!\s*(?:jeu|jeux|games?|logements?|cr[eé]dits?|habitations?)\b)
        [^»]{0,80}»
      | coop[eé]ratives?\s+enercoop\b
      | \benercoop\b.{0,200}\bcoop[eé]ratives?\b
      | grocers?(?:['’]s|s['’])?\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | worker[\s-]owned\s+and\s+community[\s-]owned\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | purchasing\s+and\s+services\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | fishers?(?:['’]s|s['’])?\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | coop[eé]ratives?\s+d['’]emploi\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?|habitations?)\b)
      | coop[eé]ratives?\s+lait\b
        (?!\s+(?:jeu|jeux|games?|logements?|cr[eé]dits?|habitations?)\b)
      | cooperative\s+businesses\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|housing|agreements?)\b)
      | cooperatives?\s+launched\b
        (?!\s+(?:\w+\s+){0,4}(?:(?:board\s+)?games?|mode|gameplay)\b)
      | basics\s+of\s+a\s+new\s+co-?op\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | finance\s+[eé]thique,?\s+coop[eé]rative\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?|habitations?)\b)
      | neighbors\s+co-?ops?\b
        (?!\s+(?:shares?|(?:board\s+)?games?|mode|gameplay)\b)
        .{0,200}\bsolar\b
      | \bsolar\b.{0,200}\bneighbors\s+co-?ops?\b
        (?!\s+(?:shares?|(?:board\s+)?games?|mode|gameplay)\b)
      | neighbors\s+solar\s+co-?ops?\b
        (?!\s+(?:shares?|(?:board\s+)?games?|mode|gameplay)\b)
      | customer-owned\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | driver-owned\s+taxi\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | coop[eé]ratives?\s+de\s+livres\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | coop[eé]ratives?\s+de\s+planteurs?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | r[eé]seaux?\s+soci(?:al|aux)\b
        (?:(?!\b(?:jeu|jeux|games?|logement|cr[eé]dits?)\b).){0,200}
        sous\s+forme\s+de\s+coop[eé]ratives?\b
      | mara[iî]chers?.{0,180}coop[eé]ratives?\b
      | coop[eé]ratives?.{0,180}mara[iî]chers?\b
      | own\s+the\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
        .{0,60}\bone\s+vote\s+each\b
      | \bla\s+coop[eé]rative\s+
        (?-i:
          (?:
            À\s+
            (?!(?i:\S*games?\b))
            [A-ZÀ-ÖØ-Þ][\wÀ-ÿ'’-]{1,}
            |
            (?:La\s+|Le\s+|L['’])?
            (?!(?i:\S*games?\b))
            [A-ZÀ-ÖØ-Þ][\wÀ-ÿ'’-]{2,}
          )
          \b
        )
        (?!\s+(?:jeu|jeux|games?|logements?|cr[eé]dits?|habitations?)\b)
      | groupes?\s+coop[eé]ratifs?\s+agricoles\b
        (?!(?:\s+\w+){0,6}\s+
          (?:jeu|jeux|games?|logements?|cr[eé]dits?|habitations?)\b)
      | \bcooperatives?\b
        (?!\s+(?:breeding|(?:board\s+)?games?|mode|gameplay)\b)
        (?:(?!\b(?:breeding|(?:board\s+)?games?)\b).){0,50}
        \blivestock\b
        (?!\s+breeding\b)
      | formed\s+a\s+cooperatives?\b
        (?!(?:\s+\w+){0,8}\s+
          (?:(?:board\s+)?games?|mode|gameplay|agreements?|housing|apartments?)\b)
      | consumer[\s-]driven\s+cooperatives?\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative[\s-]run\b
        (?!\s+(?:(?:board\s+)?games?|servers?|modes?|gameplay)\b)
      | cooperative\s+group\s+of\s+people\s+agreeing\s+to\s+share\b
        (?!(?:\s+\w+){0,6}\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bdairy\s+farmers\b
        (?:(?!\b(?:(?:board\s+)?games?|gameplay)\b).){0,180}
        \bnational\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | establishing\s+a\s+cooperatives?\b
        (?!(?:\s+\w+){0,6}\s+
          (?:housing|apartments?|(?:board\s+)?games?|mode|gameplay)\b)
      | sugar\s+mill\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | kirana\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+economy\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?op\s+economics\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | bicycle\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | village\s+cooperatives?\b
        (?!\s+(?:housing|apartments?|(?:board\s+)?games?|mode|gameplay)\b)
      | garden\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperatives?\s+vere\b
      | multi-state\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+market\b
        (?!\s+(?:econom(?:y|ies)|(?:board\s+)?games?|mode|gameplay)\b)
      | co-?operative\s+insurance\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | fisheries\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | plateformes?\s+coop[eé]ratives?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | annuaire\s+des\s+coop[eé]ratives?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | community\s+investment\s+co-?operatives?\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay)\b)
      | opportunity\s+development\s+co-?operatives?\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay)\b)
      | la\s+coop[eé]rative\s+du\s+
        (?!(?:jeu|jeux|games?|cr[eé]dits?|logement|habitations?)\b)
      | coop[eé]ratives?\s+des\s+planteurs?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | coop[eé]rative\s+alimentaire\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?|habitations?)\b)
      | (?<!housing\s)(?<!electric\s)(?<!utility\s)
        cooperative\s+societies\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay)\b)
      | \b\d{2,}\s+cooperative\b
        (?!\s+(?:breeding|wildfire|(?:board\s+)?games?|mode|gameplay)\b)
      | dairy\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | gpu\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | gpu\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \btheta\b
        (?:(?!\b(?:(?:board\s+)?games?|gameplay)\b).){0,180}
        \bcooperative\s+model\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | pr[eé]sentation\s+de\s+la\s+coop[eé]rative\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | coop[eé]ratives?\s+porcines?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | porcine\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | [eé]dit[eé]e?s?\b(?:\s+\S+){0,6}\s+par\s+une\s+coop[eé]rative\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | cooperative\s+nursery\s+schools?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | art\s+co[\s-]?ops?\s+galler(?:y|ies)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?op\s+bookstores?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?op\s+booksellers?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | seminary\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | (?<!not\s)legally\s+a\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|apartments?|buildings?|listings?|housing)\b)
      | \bcocoa\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bworker(?:s['’]?|['’]s)?\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \brepair[\s-]co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bace\s+hardwares?\b.{0,160}\bco-?ops?\b
      | \bshifts?\s+at\s+my\s+art\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bco-?op\s+authors?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bon\s+our\s+shelves\b.{0,280}\bour\s+co-?ops?\b
      | \bseaweed\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bcooperative\s+marketing\s+organizations?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \blocal\s+farm\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+restaurants?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | restaurant\s+to\s+go\s+co-?ops?\b
      | \bcooperative\s+land[\s-]ownership\s+model\b
        (?!\s+(?:for\s+)?(?:housing|apartments?|(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+and\s+mutual\s+insurance\b
      | cooperative\s+enterprise\s+and\s+market\s+economy\b
      | \bsouharda\b
      | co-?op\s+farms?\b
        (?!\s+(?:(?:board\s+)?games?|sim|simulator|mode|gameplay)\b)
      | co-?op\s+cloud\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | consumer\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|housing|apartments?)\b)
      | \bbig\s+solar\s+co-?op\b
      | \bcouncils?\s+of\s+co-?operatives\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?operative\s+development\s+cent(?:er|re)s?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bco-?ops?\s+form,?\s+vote\b
      | through\s+a\s+co-?operative,\s+lead,?\s+manage\s+and\s+run\b
      | co-?operative\s+labels?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
        .{0,80}\b(?:records?|musicians)\b
      | organized\s+in\s+co-?operatives\b
        (?!\s+(?:housing|(?:board\s+)?games?|mode|gameplay)\b)
      | \bco-?operatives?\b[\s\S]{0,180}\bconvert\s+older\s+(?:cars|trucks|boats|bikes)\b
      | \bconvert\s+older\s+(?:cars|trucks|boats|bikes)\b[\s\S]{0,180}\bco-?operatives?\b
      | \byolla\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | (?:resisting\s+injustice|criminal\s+intent)[\s\S]{0,120}lysander\s+spooner\b
      | lysander\s+spooner\b[\s\S]{0,120}(?:resisting\s+injustice|criminal\s+intent)
      | workers[\s-]run\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | farmer[\s-]owned(?:\s+and\s+[a-z]+){1,2}\s+co[\s-]?(?:operative|op)s?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
        .{0,160}\bworker[\s-]owned\b
      | worker[\s-]owned\b
        (?:(?!\b(?:electric|utility|rural|housing)\b).){0,180}
        \bco-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|law\s+enforcement)\b)
      | worker[\s-]owned\b
        (?:(?!\b(?:electric|utility|rural|housing)\b).){0,180}
        \bco-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|law\s+enforcement)\b)
      | \bfirst\s+co-?ops?\s+formed\s+under\b
      | (?<!health\s)insurance\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperatives?\s+owned\s+by\s+(?:its|their)\s+members\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | coop[eé]ratives?\s+viticoles?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | health\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|breeding)\b)
      | outdoor\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
        .{0,160}\bshared\s+ownership\b
      | co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
        .{0,120}\bwiner(?:y|ies)\b
      | cooperative\s+business\s+models?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
        .{0,80}\bworkers\s+own\s+the\s+platform\b
      | community\s+energy\s+co-?ops?\b
        (?!\s+(?:shares?|(?:board\s+)?games?|mode|gameplay)\b)
      | community\s+energy\s+co-?operatives?\b
        (?!\s+(?:shares?|(?:board\s+)?games?|mode|gameplay)\b)
      | (?<!housing\s)(?<!student\s)(?<!apartment\s)
        co-?ops?\s+are\s+owned\s+by\s+(?:their|its)\s+members\b
      | artist-cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+insider\b
      | jointly\s+own\s+wakefern\b
      | east\s+clare\s+co-?ops?\b
      | coop[eé]rative\s+qui\s+fait\s+des\s+chauffeurs\b
      | lanc[eé]\s+une\s+coop[eé]rative\b
        .{0,120}\b(?:pain|boulangerie)\b
      | credit\s+unions?\b
        .{0,240}\b(?:merging|merged|merges|merge)\s+with\s+(?:\w+\s+){0,4}cooperative\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+balance\s+sheets?\b
      | cooperative\s+cet1\b
      | mutual\s+own\s+funds?\b
      | coop[eé]rative\s+qui\s+appartient\b
        (?!\s+(?:(?:au|aux|de|du)\s+)?(?:jeu|jeux|(?:board\s+)?games?|logement|cr[eé]dits?|habitations?)\b)
      | subvert\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | innovation\s+coop[eé]rative\b
        (?!\s+(?:(?:au|aux|de|du)\s+)?(?:jeu|jeux|(?:board\s+)?games?|logement|cr[eé]dits?|habitations?)\b)
      | become\s+a\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | boise\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | yoga\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | moscowinvestment\.coop\b
      | labs\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | supermarket\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | coop[eé]ratives?\s+ol[eé]icoles?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logements?|cr[eé]dits?|habitations?)\b)
      | moulin\s+[àa]\s+huile\s+coop[eé]ratifs?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logements?|cr[eé]dits?|habitations?)\b)
      | music\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | employee[\s-]?ownership\b
        .{0,160}\bco-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bco-?ops?\b
        .{0,160}\bemployee[\s-]?ownership\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | peninsula\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | consumers['’]?\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+retail\s+stores?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | rochdale\s+(?:society\s+of\s+equitable\s+)?pioneers\b
      | cooperative-owned\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | constitu[eé]e?\s+en\s+coop[eé]rative\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logements?|cr[eé]dits?|habitations?)\b)
      | our\s+table\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | catalyst\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | mountain\s+equipment.{0,40}co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bmedicoop\b
      | \#?coops?\s+and\s+\#?mutuals\b
      | thermal\s+energy\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | district\s+heating\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | hydropower\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperatives?\s+to\s+provide\s+health\s+insurance\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | (?<!stardew\s)farm(?:ing)?\s+co-?ops?\b
        (?!\s+(?:with|(?:board\s+)?games?|sim|simulator|mode|gameplay)\b)
      | fisherm[ae]n(?:['’]s|s['’])?\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | fisherm[ae]n(?:['’]s|s['’])?\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | coop[eé]ratives?\s+de\s+p[eê]cheurs?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | coop[eé]ratives?\s+vinicoles?\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | publishing/author\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | coop[eé]ratives?\s+de\s+citoyen
        (?!\s*(?:jeu|jeux|games?|logement|cr[eé]dits?)\b)
      | brick\s+house\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperatively\s+owned\s+ai\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative,?\s+democratically\s+governed\s+ai\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+for\s+ai\s+inference\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | member[\s-]owned(?:\s+\w+){0,4}\s+cooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay|electric|utility)\b)
      | first\s+cooperative\s+shops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | reinvigorates\s+this\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?ops?\s+helping\s+communities\b.{0,120}\bsolar\b
        (?!\s+(?:share|shares|(?:board\s+)?games?|mode|gameplay)\b)
      | fund\s+for\s+international\s+cooperative\s+development\b
      | northsky\b.{0,80}\bcooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperatives?\b.{0,80}\bnorthsky\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \busfwc\b
      | g\s*&\s*t\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+conglomeration\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?op\s+creamer(?:y|ies)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?op\s+refiner(?:y|ies)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?op\s+sectors?\b
        (?!\s+(?:of\s+)?(?:(?:board\s+)?games?|mode|gameplay)\b)
      | brass\s+strap\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | west\s+chester\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+finance\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+financial\s+institutions?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \#?cooperative\s+alternatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?ops?\s+of\s+\d+\b
        (?!\s+(?:players?|(?:board\s+)?games?|mode|gameplay)\b)
        .{0,160}\b(?:share\s+houses?|fruit|veg(?:etables?)?|grocer(?:y|ies)|buying|shopping)\b
      | minnesota[\s-]+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | (?<!health\s)insurance\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-?ops?\s+repair\s+shops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | farm\s+cooperative\s+development\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+grain\s+storage\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative[\s-]finance\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+loans?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | banque\s+[eé]thique\s+coop[eé]rative\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?|habitations?)\b)
      | coop[eé]ratives?\s+d['’][eé]dition\b
        (?!\s+(?:de\s+)?(?:logement|cr[eé]dits?|habitations?)\b)
      | car\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+auto\s+network\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | data\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | recycling\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperatives?\s+a\s+prevalenza\s+femminile\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | democracy\b.{0,80}\bat\s+a\s+co-?ops?\b
      | worker[\s-]owned\s+software\s+compan(?:y|ies)\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | coop[eé]ratives?\s+tiers[\s-]?lieux\b
        (?!\s+(?:de\s+)?(?:jeu|jeux|games?|logement|cr[eé]dits?|habitations?)\b)
      | \bai\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | tech\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | tech\s+co-?operatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperative\s+software\s+network\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | robo[\s-]?co-?ops?(?![A-Za-z0-9])
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | micro[\s-]?harvests?\b.{0,200}\bcooperatives?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | cooperatives?\b.{0,200}\bmicro[\s-]?harvests?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \bsaccos?\b
      | agri\s+\#?co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | bicycle\s+co-?ops?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-ops?\s+and\s+mutuals\b
      | cooperative\s+development\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | co-op\s+development\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | \blegacoop\b
      | \bcoop[eé]rateurs\b
      | dairy\s+development\b.{0,160}\bcooperatives?\b
      | cooperatives?\b.{0,160}\bdairy\s+development\b
      | cooperatives?\s+lends?\b
        (?!\s+(?:(?:board\s+)?games?|mode|gameplay)\b)
      | planned\s+cooperatives?\b
        (?!\s+(?:housing|apartments?|(?:board\s+)?games?|mode|gameplay)\b)
      | fourri[eè]re\s+[aà]\s+v[eé]los\b.{0,200}\bcoop[eé]ratives?\b
      | coop[eé]ratives?\b.{0,200}\bfourri[eè]re\s+[aà]\s+v[eé]los\b
      | neighbors?\s+can\s+be\s+a\s+co-?ops?\b
      | buy\s+food\s+wholesale\b.{0,80}\bco-?ops?\b
      | co-?ops?\b.{0,80}\bbuy\s+food\s+wholesale\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Ambiguous terms that need institutional context (or the decider).
# Includes bare anarchism, mutual aid, and broad left-market labels.
_AMBIGUOUS_TERM = re.compile(
    r"""
    (?:
        \#anarchism\b
      | \#anarchist\b
      | \#anarchy\b
      | \#mutualaid\b
      | \#directaction\b
      | \banarchism\b
      | \banarchists?\b
      | \banarchy\b
      | \blibertarian\b
      | libertarian\s+socialis(?:m|t)s?
      | individualist\s+anarch
      | \bautonom(?:y|ous|ist)s?\b
      | direct\s+action
      | mutual\s+aid
      | \bcommunes?\b
      | decentraliz(?:e|ed|ing|ation)
      | \bcooperatives?\b
      | \bco[\s-]?ops?\b
      | free\s+association
      | \breciprocity\b
      | \bsocialis(?:m|t)s?\b
      | free\s+the\s+people
      | no\s+rulers
      | power\s+to\s+the\s+people
      | without\s+(?:bosses|rulers|masters|landlords)
      | anti[\s-]?authoritarian
      | anti[\s-]?capitalis(?:m|t)
      | social[\s-]ecology\b
      | \bcommunalism\b
      | \bconfederalism\b
      | dual\s+power
      | \brojava\b
      | \baanes\b
      | \bdaanes\b
      | shop\s+committee
      | solidarity\s+union
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Context that unlocks ambiguous terms toward keep.
# Intentionally excludes bare "anarchy" / "anarchist" / "anarchism" and bare
# "mutual aid" — those are the ambiguous terms being gated.
_MUTUALIST_CONTEXT = re.compile(
    r"""
    (?:
        \bmutualism\b
      | \bmutualists?\b
      | \bproudhon\b
      | proudhonian
      | josiah\s+warren
      | benjamin\s+tucker
      | lysander\s+spooner
      | william\s+b\.?\s+greene
      | dyer\s+lum
      | kevin\s+carson
      | \bkropotkin\b
      | center\s+for\s+a\s+stateless\s+society
      | \bc4ss\b
      | occupancy[\s-]and[\s-]use
      | possession\s+(?:not|vs\.?|versus)\s+property
      | property\s+is\s+theft
      | mutual\s+credit
      | free\s+bank(?:ing|s)?
      | people'?s\s+bank
      | cost\s+the\s+limit\s+of\s+price
      | equitable\s+commerce
      | \bagorism\b
      | \bagorists?\b
      | left[\s-]?wing\s+market
      | market\s+anarch
      | free[\s-]market\s+anti[\s-]?capital
      | anti[\s-]?capitalist\s+free[\s-]market
      | mutualist\s+economics?
      | left[\s-]?libertarian
      | \bbookchin\b
      | libertarian\s+municipalism
      | democratic\s+confederalism
      | municipal\s+assembl
      | neighborhood\s+assembl
      | community\s+land\s+trusts?
      | \btime[\s-]?banks?\b
      | worker(?:s['’]?|['’]s)?\s+cooperatives?\b
      | worker(?:s['’]?|['’]s)?\s+co[\s-]?ops?\b
      | platform\s+cooperatives?\b
      | (?<![\w-])platform\s+co[\s-]?ops?\b(?!\s+(?:puzzle|game|games|mode|gameplay)\b)
      | \bplatformco-?ops?\b
      | (?:soft|sott)ware\s+co[\s-]?(?:operatives?|ops?)\b
      | faire\s+(?:vos|ses|mes)\s+courses.{0,80}coop[eé]rative\b
      | coop[eé]rative\s+qui\s+r[eé]habilite\s+des\s+appartements\b
      | food\s+co[\s-]?(?:operatives?|ops?)\b
      | grocery\s+co[\s-]?(?:operatives?|ops?)\b
      | non[\s-]?profit\s+co[\s-]?(?:operatives?|ops?)\b
      | \bco-?operative\s+charters?\b(?!\s+(?:schools?|academ(?:y|ies)|campus)\b)
      | worker[\s-]owned\s+co[\s-]?(?:operatives?|ops?)\b
      | farming(?:\s+\w+){0,1}\s+cooperatives?\b
      | coop[eé]ratives?\s+agricoles?\b
      | loomio\s+co[\s-]?(?:operatives?|ops?)\b
      | (?:became|become)\s+(?:a\s+)?homeowners?\s+at\s+
        (?:[\w'’-]+\s+){0,5}co[\s-]?ops?\b
      | volunteer\s+labou?r\s+shifts?.{0,80}co[\s-]?ops?\b
      | coop[eé]ratives?.{0,60}conseil\s+d['’]administration
      | community\s+currenc(?:y|ies)
      | \bmondragon\b
      | farmer\s+cooperatives?\b
      | processing\s+cooperatives?\b
      | bookshop\s+co-?operatives?\b
      | (?<!social\s)media\s+co-?ops?\b
      | artists?\s+cooperative\s+galler(?:y|ies)\b
      | co-?op\s+art\s+galler(?:y|ies)\b
      | cooperative\s+umbrella\s+orgs?\b
      | non[\s-]?profit/co-?operatives?\b
      | co-?op\s+of\s+(?:[\w'’-]+\s+){0,6}family\s+farms\b
      | co-?op\s+movement\b
      | co-?operativeheritage\.coop\b
      | cooperative\s+newsrooms?\b
      | coop[eé]rative.{0,160}vente\s+de\s+livres
      | co-?op\s+of\s+(?:[\w'’-]+\s+){0,6}dairies\b
      | coop[eé]rative\s+pour\s+seniors\b
      | cooperativ[ae]\s+di\s+comunit[aà]\b
      | cave\s+coop[eé]rative\b
      | co-?ops?\b.{0,40}\bpay\s+to\s+be\s+a\s+members?\b
      | entreprises\s+s['’]unissent\s+en\s+coop[eé]rative\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Subjects that stay dropped until an institutional cue is also present.
# "Social ecology" alone is academic or Bookchin; "communalism" is often
# sectarian politics; "confederalism" is often the EU; "Rojava" is often war.
_INSTITUTION_SUBJECT = re.compile(
    r"""
    (?:
        social[\s-]ecology\b
      | \bcommunalism\b
      | \bconfederalism\b
      | dual\s+power
      | \brojava\b
      | \baanes\b
      | \bdaanes\b
      | shop\s+committee
      | solidarity\s+union
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Cues that unlock those subjects. Bare "council" and bare "assembly" are
# intentionally absent.
_INSTITUTION_CUE = re.compile(
    r"""
    (?:
        \bcommunes?\b
      | \bcooperatives?\b
      | \bco[\s-]?ops?\b
      | municipal\s+assembl
      | neighborhood\s+assembl
      | people'?s\s+assembl
      | women'?s\s+(?:council|assembl|cooperative|co[\s-]?op)
      | community\s+land\s+trusts?
      | \btime[\s-]?banks?\b
      | worker(?:s['’]?|['’]s)?\s+co(?:operatives?|[\s-]?ops?)\b
      | platform\s+co(?:operatives?|[\s-]?ops?)
      | community\s+currenc
      | \bbookchin\b
      | libertarian\s+municipalism
      | democratic\s+confederalism
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Hard negatives that always win over an otherwise-strong phrase when they
# clearly indicate right-"libertarian" / ancap / entertainment collisions.
# Collisions that should not be rescued by a nearby strong mutualist phrase.
# Plain "anarcho-capitalism" is intentionally absent from this set so critiques
# like "mutualism is not anarcho-capitalism" can still keep via
# strong_positive_over_negative.
#
# "Free-market anarchism" is NOT a hard negative: left-wing market anarchists
# use that phrase. Ancap is caught via Rothbard/Hoppe/Mises/voluntaryism/
# property-rights anarchism / explicit ancap labels instead.
#
# VRChat, roleplay packs, and shrine invites are the same kind of collision:
# an in-scope ideology name does not make a fandom or adult social club
# into a commune, assembly, or cooperative. A death hoax in the post's own
# words is not rescued by an in-scope link card. Seeing someone check out
# at a food co-op is a sighting, not the cooperative. Going to a food co-op
# and buying groceries is a diary errand, not the cooperative. Buying an item
# at the food co-op is the same errand. Taking a meal from the food co-op hot
# bar is the same errand. Complimenting the cookies at a food co-op is the
# same errand. Chilling at a co-op coffee shop is the same kind of
# diary. A Bookchin line that only captions supermarket bananas left out at
# varying ripeness is a grocery note. A library catalog consortium, including
# OCLC, is not a mutualist institution. A chamber
# anniversary feature that calls a store a local business and community
# cooperative is an ad for the shop. A matching-gift drive is a pledge.
# "Give monthly" is that pledge even when the post says worker-owner.
# A register round-up is checkout charity, not the cooperative.
# Mondragon the federation is not a given name followed by Mondragon.
# A fuel-price board that names a community cooperative is a rate notice.
# A Kropotkin title on wildlife, interspecies cooperation, or an evolutionary
# superpower in organisms is biology.
# A comic punchline about a co-op Hooters is not a cooperative.
# A first-person plan to open a non-profit co-op is a personal wish,
# not an institution people can use. Wanting to be a co-op founder is
# the same wish. Wanting a worker co-op among one's clients is the same
# wish. A token-priced cooperative, including a tkn.fun pitch,
# is a crypto offering. A non-profit cooperative that only
# provides free dinners is charity. A volunteer cooperative
# planning group for a festival is not a durable institution.
# A slogan that lists a free food co-op farm with housing for
# unhomed people is not a cooperative people can use.
# A housing co-op named only as the setting of a plant-milk
# or nutrition anecdote is a personal diary. A dining co-op
# that serves pay-what-you-can community meals is charity.
# Free banking of tokenized money is a payments paper, not
# mutual credit or a mutual bank.
# Tasting a workers-cooperative beer or wine is a product
# compliment, not the cooperative.
# An intrusive-thought daydream about starting a farming
# cooperative is a personal wish, not an institution people
# can use. A legal requirement that large firms become worker
# cooperatives is state-capacity reform.
# Rural co-ops praised for reliable, affordable power are
# electric utilities. A branded program list that names a
# food co-op as a skills class is not a cooperative people
# can use. Vacation directions to an artist co-op in a mall
# are a shopping tip. A consultancy pitch that says join our
# cooperative community is a product offer.
_HARD_NEGATIVE_BLOCKS_STRONG = re.compile(
    r"""
    (?:
        sons\s+of\s+anarchy
      | anarchy\s+online
      | decentralized\s+finance
      | \bdefi\b
      | \bweb3\b
      | sovereign\s+citizens?
      | mises\s+institute
      | \brothbard\b
      | \bhoppean\b
      | hans[\s-]hermann\s+hoppe
      | \bvoluntaryism\b
      | property[\s-]rights\s+anarch
      | \bmartyrs?\b
      | \bmartyrdom\b
      | \bvrchat\b
      | tiny\s+sweethearts
      | communal\s+shrine
      | \bgoddess(?:['’]s)?\s+pack\b
      | apparent\s+deaths
      | \#a2council\b
      | has\s+been\s+verified\s+by\s+@
      | \bshare\s+offers?\b
      | \bkickstarters?\b
      | monthly\s+gifts?\b.{0,40}\bmatch(?:ed|ing)?\b
      | \bgive\s+monthly\b
      | bipartisan.{0,200}community\s+land\s+trusts?
      | brought\s+up\s+community\s+land\s+trusts?
      | \bsaw\b.{0,60}\bchecking\s+out\b.{0,80}\bfood\s+co[\s-]?(?:operatives?|ops?)\b
      | \bwent\s+to\b.{0,80}\bfood\s+co[\s-]?(?:operatives?|ops?)\b.{0,80}\b(?:got|bought)\s+a\b
      | \bbuying\s+(?:(?:a|an|some|the|my)\s+)?\w+\s+at\s+the\s+
        food\s+co[\s-]?(?:operatives?|ops?)\b
      | \bchilling\s+at\s+the\b.{0,80}
        \bco[\s-]?(?:operatives?|ops?)\s+coffee\s+shops?\b
      | local\s+business\s+and\s+community\s+co-?operatives?\b
      | cheapest\s+(?:diesel|petrol|unleaded)\b.{0,240}co-?(?:operatives?|ops?)\b
      | co-?(?:operatives?|ops?)\b.{0,240}cheapest\s+(?:diesel|petrol|unleaded)\b
      | \b\d+(?:\.\d+)?p/l\b.{0,200}co-?(?:operatives?|ops?)\b
      | co-?(?:operatives?|ops?)\b.{0,200}\b\d+(?:\.\d+)?p/l\b
      | interspecies\s+cooperation\b
      | fascinating\s+bit\s+of\s+biology\b
      | \bkropotkin\b.{0,240}\bevolutionary\s+superpower\b.{0,80}\borganisms\b
      | co-?ops?\s+hooters\b
      | \bregister\s+round[\s-]?ups?\b
      | \bfrom\s+the\s+food\s+co[\s-]?(?:operatives?|ops?)(?:['’]s)?\s+hot\s+bars?\b
      | \bcookies\s+for\s+the\b.{0,60}\bfood\s+co[\s-]?(?:operatives?|ops?)\b
      | \bnational\s+care\s+service\b
      | \bbookchin\b.{0,500}\bbananas?\b.{0,120}\bripeness\b
      | \bbananas?\b.{0,120}\bripeness\b.{0,500}\bbookchin\b
      | \boclc\b
      | non-?profit\s+cooperative\s+organization\b.{0,240}\blibrar(?:y|ies)\b
      | \bso\s+I\s+can\s+open\s+a\b.{0,60}
        \bnon[\s-]?profit\s+co[\s-]?(?:operatives?|ops?)\b
      | \bi\s+want\s+to\s+be\b.{0,80}
        \bco[\s-]?(?:operatives?|ops?)\s+founders?\b
      | \bi\s+want\s+to\s+have\b.{0,60}
        \bworker(?:s['’]?|['’]s)?\s+co[\s-]?ops?\b.{0,40}
        \b(?:amongst|among)\s+my\s+clients\b
      | \btoken\s+value\b.{0,160}\bco[\s-]?(?:operatives?|ops?)\b
      | \bco[\s-]?(?:operatives?|ops?)\b.{0,160}\btoken\s+value\b
      | \btkn\.fun\b
      | \bparts?\s+sociales\b
      | providing\s+free\s+dinners\b
      | volunteer\s+cooperative\s+planning\s+group\b
      | free\s+food\s+co-?ops?\s+farm\b.{0,120}
        \bhousing\s+for\s+unhomed\b
      | housing\s+co[\s-]?ops?\b.{0,240}\b(?:almond|soy|oat|plant)\s+milks?\b
      | \b(?:almond|soy|oat|plant)\s+milks?\b.{0,240}housing\s+co[\s-]?ops?\b
      | pay[\s-]what[\s-]you[\s-]can\b.{0,200}
        (?:dining\s+co[\s-]?ops?|vegan\s+food|feed\s+each\s+other)
      | (?:dining\s+co[\s-]?ops?|feed\s+each\s+other).{0,200}
        pay[\s-]what[\s-]you[\s-]can
      | \bfree\s+bank(?:ing|s)?\b.{0,80}\btokeni[sz]ed\s+money\b
      | \btokeni[sz]ed\s+money\b.{0,80}\bfree\s+bank(?:ing|s)?\b
      | worker(?:s['’]?|['’]s)?\s+cooperatives?\b.{0,80}
        \b(?:barley\s+wines?|beers?|wines?|ipas?|ales?|lagers?|stouts?|ciders?)\b
        .{0,40}\b(?:lovely|delicious|tasty)\b
      | \b(?:lovely|delicious|tasty)\b.{0,40}
        \b(?:barley\s+wines?|beers?|wines?|ipas?|ales?|lagers?|stouts?|ciders?)\b
        .{0,80}worker(?:s['’]?|['’]s)?\s+cooperatives?\b
      | \bintrusive\s+thoughts\b.{0,240}
        \b(?:farming\s+)?co-?operatives?\b
      | \brequired\s+to\s+be\s+organi[sz]ed\s+as\s+
        worker\s+co-?operatives?\b
      | rural\s+co-?ops?\b.{0,180}\b(?:affordable\s+)?(?:power|electricity)\b
      | \b(?:affordable\s+)?(?:power|electricity)\b.{0,180}rural\s+co-?ops?\b
      | food\s+co[\s-]?ops?\b.{0,40}food\s*&\s*skills\b
      | (?:tech\s+lab|ai\s+academy|income\s+lab).{0,240}
        food\s+co[\s-]?ops?\b
      | food\s+co[\s-]?ops?\b.{0,240}
        (?:tech\s+lab|ai\s+academy|income\s+lab)
      | artists?\s+co-?ops?\b.{0,320}\b(?:mall|walk\s+straight|located\s+at)\b
      | \b(?:mall|walk\s+straight|located\s+at)\b.{0,320}artists?\s+co-?ops?\b
      | join\s+our\s+cooperative\s+community\b.{0,240}
        \b(?:consultancy|lowest\s+cost|vibe\s+coding)\b
      | \b(?:consultancy|lowest\s+cost|vibe\s+coding)\b.{0,240}
        join\s+our\s+cooperative\s+community\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_HARD_NEGATIVE = re.compile(
    r"""
    (?:
        anarcho[\s-]?capitalis(?:m|t)s?
      | \bancaps?\b
      | \banarcho[\s-]?cap\b
      | \brothbard\b
      | \bhoppean\b
      | hans[\s-]hermann\s+hoppe
      | mises\s+institute
      | \bvoluntaryism\b
      | property[\s-]rights\s+anarch
      | sons\s+of\s+anarchy
      | anarchy\s+online
      | decentralized\s+(?:finance|exchange|autonomous\s+organization)
      | \bdefi\b
      | \bnfts?\b.{0,40}decentral
      | decentral.{0,40}\bnfts?\b
      | \bweb3\b
      | sovereign\s+citizens?
      | this\s+is\s+anarchy!
      | pure\s+chaos\s+anarchy
      | state\s+of\s+anarchy
      | \bmartyrs?\b
      | \bmartyrdom\b
      | armed\s+struggle
      | people'?s\s+war
      | \binsurrectionary\b
      | \bvrchat\b
      | tiny\s+sweethearts
      | communal\s+shrine
      | \bgoddess(?:['’]s)?\s+pack\b
      | apparent\s+deaths
      | \#a2council\b
      | has\s+been\s+verified\s+by\s+@
      | \bshare\s+offers?\b
      | \bkickstarters?\b
      | monthly\s+gifts?\b.{0,40}\bmatch(?:ed|ing)?\b
      | \bgive\s+monthly\b
      | bipartisan.{0,200}community\s+land\s+trusts?
      | brought\s+up\s+community\s+land\s+trusts?
      | \bsaw\b.{0,60}\bchecking\s+out\b.{0,80}\bfood\s+co[\s-]?(?:operatives?|ops?)\b
      | \bwent\s+to\b.{0,80}\bfood\s+co[\s-]?(?:operatives?|ops?)\b.{0,80}\b(?:got|bought)\s+a\b
      | \bbuying\s+(?:(?:a|an|some|the|my)\s+)?\w+\s+at\s+the\s+
        food\s+co[\s-]?(?:operatives?|ops?)\b
      | \bchilling\s+at\s+the\b.{0,80}
        \bco[\s-]?(?:operatives?|ops?)\s+coffee\s+shops?\b
      | local\s+business\s+and\s+community\s+co-?operatives?\b
      | cheapest\s+(?:diesel|petrol|unleaded)\b.{0,240}co-?(?:operatives?|ops?)\b
      | co-?(?:operatives?|ops?)\b.{0,240}cheapest\s+(?:diesel|petrol|unleaded)\b
      | \b\d+(?:\.\d+)?p/l\b.{0,200}co-?(?:operatives?|ops?)\b
      | co-?(?:operatives?|ops?)\b.{0,200}\b\d+(?:\.\d+)?p/l\b
      | interspecies\s+cooperation\b
      | fascinating\s+bit\s+of\s+biology\b
      | \bkropotkin\b.{0,240}\bevolutionary\s+superpower\b.{0,80}\borganisms\b
      | co-?ops?\s+hooters\b
      | \bregister\s+round[\s-]?ups?\b
      | \bfrom\s+the\s+food\s+co[\s-]?(?:operatives?|ops?)(?:['’]s)?\s+hot\s+bars?\b
      | \bcookies\s+for\s+the\b.{0,60}\bfood\s+co[\s-]?(?:operatives?|ops?)\b
      | \bnational\s+care\s+service\b
      | \bbookchin\b.{0,500}\bbananas?\b.{0,120}\bripeness\b
      | \bbananas?\b.{0,120}\bripeness\b.{0,500}\bbookchin\b
      | \boclc\b
      | non-?profit\s+cooperative\s+organization\b.{0,240}\blibrar(?:y|ies)\b
      | \bso\s+I\s+can\s+open\s+a\b.{0,60}
        \bnon[\s-]?profit\s+co[\s-]?(?:operatives?|ops?)\b
      | \bi\s+want\s+to\s+be\b.{0,80}
        \bco[\s-]?(?:operatives?|ops?)\s+founders?\b
      | \bi\s+want\s+to\s+have\b.{0,60}
        \bworker(?:s['’]?|['’]s)?\s+co[\s-]?ops?\b.{0,40}
        \b(?:amongst|among)\s+my\s+clients\b
      | \btoken\s+value\b.{0,160}\bco[\s-]?(?:operatives?|ops?)\b
      | \bco[\s-]?(?:operatives?|ops?)\b.{0,160}\btoken\s+value\b
      | \btkn\.fun\b
      | \bparts?\s+sociales\b
      | providing\s+free\s+dinners\b
      | volunteer\s+cooperative\s+planning\s+group\b
      | free\s+food\s+co-?ops?\s+farm\b.{0,120}
        \bhousing\s+for\s+unhomed\b
      | housing\s+co[\s-]?ops?\b.{0,240}\b(?:almond|soy|oat|plant)\s+milks?\b
      | \b(?:almond|soy|oat|plant)\s+milks?\b.{0,240}housing\s+co[\s-]?ops?\b
      | pay[\s-]what[\s-]you[\s-]can\b.{0,200}
        (?:dining\s+co[\s-]?ops?|vegan\s+food|feed\s+each\s+other)
      | (?:dining\s+co[\s-]?ops?|feed\s+each\s+other).{0,200}
        pay[\s-]what[\s-]you[\s-]can
      | \bfree\s+bank(?:ing|s)?\b.{0,80}\btokeni[sz]ed\s+money\b
      | \btokeni[sz]ed\s+money\b.{0,80}\bfree\s+bank(?:ing|s)?\b
      | worker(?:s['’]?|['’]s)?\s+cooperatives?\b.{0,80}
        \b(?:barley\s+wines?|beers?|wines?|ipas?|ales?|lagers?|stouts?|ciders?)\b
        .{0,40}\b(?:lovely|delicious|tasty)\b
      | \b(?:lovely|delicious|tasty)\b.{0,40}
        \b(?:barley\s+wines?|beers?|wines?|ipas?|ales?|lagers?|stouts?|ciders?)\b
        .{0,80}worker(?:s['’]?|['’]s)?\s+cooperatives?\b
      | \bintrusive\s+thoughts\b.{0,240}
        \b(?:farming\s+)?co-?operatives?\b
      | \brequired\s+to\s+be\s+organi[sz]ed\s+as\s+
        worker\s+co-?operatives?\b
      | rural\s+co-?ops?\b.{0,180}\b(?:affordable\s+)?(?:power|electricity)\b
      | \b(?:affordable\s+)?(?:power|electricity)\b.{0,180}rural\s+co-?ops?\b
      | food\s+co[\s-]?ops?\b.{0,40}food\s*&\s*skills\b
      | (?:tech\s+lab|ai\s+academy|income\s+lab).{0,240}
        food\s+co[\s-]?ops?\b
      | food\s+co[\s-]?ops?\b.{0,240}
        (?:tech\s+lab|ai\s+academy|income\s+lab)
      | artists?\s+co-?ops?\b.{0,320}\b(?:mall|walk\s+straight|located\s+at)\b
      | \b(?:mall|walk\s+straight|located\s+at)\b.{0,320}artists?\s+co-?ops?\b
      | join\s+our\s+cooperative\s+community\b.{0,240}
        \b(?:consultancy|lowest\s+cost|vibe\s+coding)\b
      | \b(?:consultancy|lowest\s+cost|vibe\s+coding)\b.{0,240}
        join\s+our\s+cooperative\s+community\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Engels-style housing slogan. Link cards often name Proudhon in the blurb
# while the title argues the opposite thesis. A mutualist or Kropotkin frame
# may quote the slogan and still keep.
_SOCIALIZE_ALL_HOUSING = re.compile(
    r'\bsociali[sz]e\s+all\s+housing\b',
    re.IGNORECASE,
)
_SOCIALIZE_ALL_HOUSING_RESCUE = re.compile(
    r"""
    (?:
        occupancy[\s-]and[\s-]use
      | possession\s+(?:not|vs\.?|versus)\s+property
      | property\s+is\s+theft
      | \bkropotkin\b
      | federated\s+commune
      | mutual\s+credit
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Commercial and central banks often use the name "People's Bank" / "Peoples Bank".
# A quarterly profit report is not Proudhon's Banque du Peuple. Mutual credit,
# free banking, or Proudhon in the same post may still discuss profit and keep.
_COMMERCIAL_PEOPLES_BANK = re.compile(
    r"""
    (?:
        people'?s\s+bank\b.{0,120}\bprofit\b.{0,40}\bquarter\b
      | \bprofit\b.{0,40}\bquarter\b.{0,120}people'?s\s+bank\b
      | people'?s\s+bank\b.{0,120}\b(?:earnings|net\s+income|shareholders?|dividends?)\b
      | \b(?:earnings|net\s+income|shareholders?|dividends?)\b.{0,120}people'?s\s+bank\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)
_COMMERCIAL_PEOPLES_BANK_RESCUE = re.compile(
    r"""
    (?:
        \bproudhon\b
      | mutual\s+credit
      | mutual\s+bank
      | banque\s+du\s+peuple
      | william\s+b\.?\s+greene
      | occupancy[\s-]and[\s-]use
      | cost\s+the\s+limit\s+of\s+price
      | equitable\s+commerce
      | \bfree\s+banking\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Upcoming-event phrasing unlocks high-confidence mutualist venues/projects.
_EVENT_CUE = re.compile(
    r"""
    \b(?:
        tonight|tomorrow|this\s+weekend|this\s+saturday|this\s+sunday|
        next\s+(?:friday|saturday|sunday|week)|
        doors(?:\s+at|\s+open)|tickets?|presale|save\s+the\s+date|join\s+us|
        open\s+mic|festival|bookfair|distro|teach[\s-]?in|assembly|
        \d{1,2}:\d{2}\s*(?:am|pm)|(?<!\d)\d{1,2}\s*(?:am|pm)\b|
        \b\d{1,2}/\d{1,2}\b|
        january|february|march|april|june|july|august|september|
        october|november|december
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

_IN_SCOPE_EVENT_VENUE = re.compile(
    r"""
    (?:
        mutualis[mt]\s+(?:meetup|reading|circle|conference|forum|bookfair)
      | mutual\s+credit\s+(?:workshop|teach[\s-]?in|meetup)
      | free\s+bank(?:ing)?\s+(?:workshop|teach[\s-]?in|meetup)
      | occupancy[\s-]and[\s-]use
      | proudhon\s+(?:reading|circle|meetup)
      | really\s*(?:\(\s*)?really[!)]*\s+free\s+markets?
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Mutual-aid token used to pair boost/ask vernacular with the phrase.
_MUTUAL_AID_TOKEN = re.compile(
    r'(?:\#mutualaid\b|mutual\s+aid)',
    re.IGNORECASE,
)

# Cheap cue that a provisional keep may be a personal money-ask. Forces a
# quality-rubric pass (solicit gate) when the classifier is available; when it
# is not, the post is dropped for precision.
#
# Includes Bluesky "HelpSky" fundraising hashtag culture and short boost/ask
# shapes that otherwise sail through on bare ``#mutualaid`` / "mutual aid".
_SOLICIT_CUE = re.compile(
    r"""
    (?:
        \bvenmo\b
      | \bcash\s*app\b
      | \bcashapp\b
      | \bpaypal(?:\.me)?\b
      | gofund\.?\s*me
      | \bgofundme\b
      | \bko-?fi\b
      | \bpatreon\b
      | please\s+(?:donate|venmo|cash\s*app|send\s+(?:money|cash|\$))
      | \bdonat(?:e|ions?)\s+to\s+me\b
      | mutual\s+aid\s+request
      | \bneed(?:s|ing)?\s+(?:mutual\s+aid|donations?|money|rent|funds?)\b
      | \bcan\s+you\s+(?:spare|send|donate)\b
      | \bsend\s+(?:me\s+)?(?:\$|money|venmo|cash)
      | \bdm\s+me\s+for\s+(?:my\s+)?(?:venmo|cash\s*app|cashapp|paypal)
      | \#helpsky\b
      | \#helpfolkslive\b
      | \#mutualaidrequest\b
      | \#mutualaidboost\b
      | \#mutualaidsaveslives\b
      | \#urgentmutualaid\b
      | \#emergencyma\b
      | \#maboost\b
      | \#madboost\b
      | \#fundsky\b
      | \#lgbtqma\b
      | \#bipocma\b
      | 💸
      | \banything\s+helps\b
      | \brent\s+due\b
      | \b(?:urgent|immediate)\b.{0,60}(?:\#mutualaid\b|mutual\s+aid|\#emergencyma\b)
      | \bplease\s+(?:help|assist|donate|boost)\b.{0,60}
        (?:\#mutualaid\b|mutual\s+aid|venmo|cash|\$|donat|rent)
      | (?:\#mutualaid\b|mutual\s+aid).{0,60}\bplease\s+(?:help|assist|donate|boost)\b
      | \b(?:bumping|boosting|amplifying|re-?sharing|passing\s+along)\b
        .{0,80}(?:\#mutualaid\b|mutual\s+aid)
      | (?:\#mutualaid\b|mutual\s+aid).{0,40}\b(?:plz|pls|please)\b
      | \b(?:plz|pls)\b.{0,40}(?:\#mutualaid\b|mutual\s+aid)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Practices the core floor drops. With a decider they get the spirit questions;
# without one they stay dropped, so offline eval does not keep the whole surface.
_SPIRIT_SURFACE = re.compile(
    r"""
    (?:
        housing\s+co[\s-]?ops?\b
      | housing\s+cooperatives?\b
      | cooperative\s+housing\b
      | co[\s-]?ops?\s+housing\b
      | co[\s-]?housing\b
      | repair\s+caf[eé]s?\b
      | tool\s+librar(?:y|ies)\b
      | community\s+fridges?\b
      | \bcommoning\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_HANDLE_MENTION = re.compile(r'(?<![\w.])@[\w.-]+', flags=re.UNICODE)

_EMBED_TEXT_MAX = 320


# Compatibility forms (mathematical bold) and unicode hyphens otherwise hide
# a co-op phrase from the same floor that plain text would hit.
_UNICODE_HYPHENS = str.maketrans(
    {
        '\u2010': '-',
        '\u2011': '-',
        '\u2012': '-',
        '\u2013': '-',
        '\u2014': '-',
        '\u2212': '-',
        '\ufe63': '-',
        '\uff0d': '-',
    }
)


def _normalize(text: str) -> str:
    unescaped = html.unescape(text or '')
    # Strip trademark signs before NFKC, which otherwise turns ™ into TM
    # and hides a co-op phrase from the same floor that plain text would hit.
    unescaped = unescaped.replace('\u2122', '').replace('\u00ae', '').replace('\u00a9', '')
    folded = unicodedata.normalize('NFKC', unescaped).translate(_UNICODE_HYPHENS)
    return re.sub(r'\s+', ' ', folded).strip()


# A capitalized given name plus Mondragon is a person. The federation is the
# bare name, including after a lowercase particle such as "de Mondragon".
_GIVEN_NAME_MONDRAGON = re.compile(r'\b([A-Z][a-z]{1,20}) Mondragon\b')


def _without_given_name_mondragon(haystack: str) -> str:
    blank = ' ' * len('Mondragon')
    return _GIVEN_NAME_MONDRAGON.sub(lambda match: f'{match.group(1)} {blank}', haystack)


def _clip_embed_text(value: object, *, max_len: int = _EMBED_TEXT_MAX) -> str:
    text = str(value or '').strip()
    if len(text) <= max_len:
        return text
    return text[:max_len].rstrip()


def _record_embed_payload(embed: object | None) -> dict[str, Any] | None:
    """Return the inner record/ref dict for quote embeds, if present."""
    if isinstance(embed, dict):
        record_obj = embed.get('record')
        if not isinstance(record_obj, dict):
            return None
        record = cast(dict[str, Any], record_obj)
        # recordWithMedia nests the quote under record.record.
        nested_obj = record.get('record')
        if isinstance(nested_obj, dict):
            nested = cast(dict[str, Any], nested_obj)
            if 'uri' in nested or 'cid' in nested or 'value' in nested or 'text' in nested:
                return nested
        return record
    record_attr = getattr(embed, 'record', None) if embed is not None else None
    if record_attr is None:
        return None
    nested_attr = getattr(record_attr, 'record', None)
    if nested_attr is not None and (
        getattr(nested_attr, 'uri', None)
        or getattr(nested_attr, 'cid', None)
        or getattr(nested_attr, 'value', None)
        or getattr(nested_attr, 'text', None)
    ):
        if isinstance(nested_attr, dict):
            return cast(dict[str, Any], nested_attr)
        uri = getattr(nested_attr, 'uri', None)
        return {'uri': uri} if uri else None
    return cast(dict[str, Any], record_attr) if isinstance(record_attr, dict) else None


def _quoted_record_text(record_payload: dict[str, Any]) -> str:
    """Best-effort text from a hydrated quote payload (AppView) or empty."""
    for key in ('value', 'record'):
        nested = record_payload.get(key)
        if isinstance(nested, dict):
            text = nested.get('text')
            if isinstance(text, str) and text.strip():
                return text
    text = record_payload.get('text')
    return text if isinstance(text, str) else ''


def is_opaque_record_embed(embed: object | None) -> bool:
    """True when a quote embed is only a strong ref (Jetstream create shape).

    Firehose records carry ``uri``/``cid`` without the quoted post body. Boost
    accounts wrap personal fundraisers this way while the outer text is just
    ``#MutualAid #HelpSky`` — without hydration we cannot see PayPal/Ko-fi in
    the quote, so mutual-aid + opaque quote is treated as solicit-shaped.
    """
    payload = _record_embed_payload(embed)
    if not payload:
        return False
    if _quoted_record_text(payload).strip():
        return False
    uri = payload.get('uri')
    cid = payload.get('cid')
    return bool(uri or cid)


def extract_alt_text(embed: object | None) -> str:
    """Pull alt text from common Bluesky embed shapes (dict or SDK-like)."""
    if not embed:
        return ''

    chunks: list[str] = []

    if isinstance(embed, dict):
        images = embed.get('images')
        if isinstance(images, list):
            for image in images:
                if not isinstance(image, dict):
                    continue
                alt = image.get('alt')
                if alt:
                    chunks.append(_clip_embed_text(alt))
        external = embed.get('external')
        if isinstance(external, dict):
            title = external.get('title')
            if title:
                chunks.append(_clip_embed_text(title))
            description = external.get('description')
            if description:
                chunks.append(_clip_embed_text(description))
        media = embed.get('media')
        if isinstance(media, dict):
            chunks.append(extract_alt_text(media))
        record_payload = _record_embed_payload(embed)
        if record_payload is not None:
            quoted = _quoted_record_text(record_payload)
            if quoted:
                chunks.append(_clip_embed_text(quoted))
            for key in ('value', 'record'):
                nested = record_payload.get(key)
                if isinstance(nested, dict):
                    chunks.append(extract_alt_text(nested.get('embed')))
                    break
            else:
                chunks.append(extract_alt_text(record_payload.get('embed')))
        return ' '.join(chunk for chunk in chunks if chunk)

    images = getattr(embed, 'images', None)
    if isinstance(images, list):
        for image in images:
            alt = getattr(image, 'alt', None)
            if alt:
                chunks.append(_clip_embed_text(alt))
    external = getattr(embed, 'external', None)
    if external is not None:
        title = getattr(external, 'title', None)
        if title:
            chunks.append(_clip_embed_text(title))
        description = getattr(external, 'description', None)
        if description:
            chunks.append(_clip_embed_text(description))
    return ' '.join(chunk for chunk in chunks if chunk)


def combine_text(text: str = '', *, alt_text: str = '', langs: Iterable[str] | None = None) -> str:
    del langs
    return _normalize(f'{text} {alt_text}')


def _normalize_langs(langs: Iterable[str] | None) -> list[str]:
    if not langs:
        return []
    out: list[str] = []
    for lang in langs:
        token = str(lang or '').strip().lower().replace('_', '-')
        if token:
            out.append(token)
    return out


def _haystack_without_handles(haystack: str) -> str:
    return _HANDLE_MENTION.sub(' ', haystack)


def _soft_prior_ambiguous(
    author_did: str | None,
    soft_prior_dids: set[str],
    term: str,
) -> MatchResult | None:
    if author_did and author_did in soft_prior_dids:
        return MatchResult(True, f'soft_prior_ambiguous:{term}')
    return None


def _match_in_scope_event(haystack: str) -> MatchResult | None:
    if not _EVENT_CUE.search(haystack):
        return None
    match = _IN_SCOPE_EVENT_VENUE.search(haystack)
    if not match:
        return None
    venue = re.sub(r'\s+', ' ', match.group(0).lower())
    return MatchResult(True, f'event_in_scope_venue:{venue}')


def looks_like_solicit(
    haystack: str,
    *,
    embed: object | None = None,
    opaque_record_embed: bool | None = None,
) -> bool:
    """True when text/alt looks like a personal money-ask or fundraising boost.

    Also true for mutual-aid posts that quote another record without hydrated
    quote text (common Jetstream shape for HelpSky-style boost accounts).
    """
    if _SOLICIT_CUE.search(haystack or ''):
        return True
    opaque = is_opaque_record_embed(embed) if opaque_record_embed is None else opaque_record_embed
    return bool(opaque and _MUTUAL_AID_TOKEN.search(haystack or ''))


def _content_filter(
    haystack: str,
    provisional: MatchResult,
    *,
    decider: DecisionBackend | None,
    embed: object | None = None,
    author_did: str | None = None,
) -> MatchResult:
    """Keep or reject a regex candidate.

    With no decider, the regex result stands, except solicit-shaped keeps,
    which drop. With a decider, its yes/no is authoritative. A decline
    (timeout, missing key, bad payload) drops the post. Images on the embed
    are downloaded and sent with the post; a failed download omits that image.
    """
    if not provisional.matched:
        return provisional
    if decider is None:
        if looks_like_solicit(haystack, embed=embed):
            return MatchResult(False, f'solicit_cue_unscored:{provisional.reason}')
        return provisional
    images = image_data_urls(embed, author_did=author_did) or None
    decision = decider.decide(haystack, images=images)
    if decision is None:
        return MatchResult(False, f'{UNSCORED_PREFIX}{provisional.reason}')
    if decision.keep:
        return MatchResult(True, f'{KEEP_PREFIX}{provisional.reason}:{decision.score:.3f}')
    return MatchResult(False, f'{REJECT_PREFIX}{provisional.reason}:{decision.score:.3f}')


def _spirit_filter(
    haystack: str,
    *,
    decider: DecisionBackend,
    embed: object | None,
    author_did: str | None,
) -> MatchResult:
    """Keep a non-core practice only when the spirit lane clears. Fail closed."""
    if looks_like_solicit(haystack, embed=embed):
        return MatchResult(False, 'solicit_cue_unscored:spirit')
    method = getattr(decider, 'decide_spirit', None)
    if not callable(method):
        return MatchResult(False, f'{UNSCORED_PREFIX}spirit')
    images = image_data_urls(embed, author_did=author_did) or None
    decision = method(haystack, images=images)
    if not isinstance(decision, SpiritDecision):
        return MatchResult(False, f'{UNSCORED_PREFIX}spirit')
    keep, label = decision.admission()
    prefix = KEEP_PREFIX if keep else REJECT_PREFIX
    return MatchResult(keep, f'{prefix}{label}')


def _maybe_spirit(
    haystack: str,
    *,
    decider: DecisionBackend | None,
    embed: object | None,
    author_did: str | None,
) -> MatchResult | None:
    """Return a spirit-lane result, or None to keep the core drop reason."""
    if decider is None or _SPIRIT_SURFACE.search(haystack) is None:
        return None
    return _spirit_filter(haystack, decider=decider, embed=embed, author_did=author_did)


def match_post(
    text: str,
    *,
    alt_text: str = '',
    langs: Iterable[str] | None = None,
    author_did: str | None = None,
    author_handle: str | None = None,
    allowlist_dids: set[str] | None = None,
    allowlist_handles: set[str] | None = None,
    blocklist_dids: set[str] | None = None,
    blocklist_handles: set[str] | None = None,
    soft_prior_dids: set[str] | None = None,
    decider: DecisionBackend | None = None,
    topic_entities: TopicEntities | None = None,
    embed: object | None = None,
    use_default_decider: bool = False,
) -> MatchResult:
    """Return whether a post belongs in the mutualism feed.

    Decision order: blocklist → allowlist → out-of-scope entity → hard
    negative / in-scope entity / strong regex → event+venue →
    ambiguous+context → soft prior → spirit surface → drop.

    When a decision model is active, it keep/rejects every candidate that
    passes the regex floor, including soft-prior ambiguous terms. Bare
    ambiguous terms with no prior stay dropped, unless the text names a
    spirit-lane practice (cohousing, housing co-op, repair cafe, tool
    library, community fridge, commoning). That lane fails closed without
    a decider. Pass ``decider`` to inject one. ``use_default_decider`` is
    the indexer path: a disabled filter leaves the regex floor in place and
    still drops solicit-shaped keeps.

    ``embed`` is the raw Bluesky embed object (Jetstream or AppView). Opaque
    quote refs paired with mutual-aid language are solicit-shaped even when
    the quoted body is not hydrated yet.
    """
    allowlist_dids = allowlist_dids or set()
    allowlist_handles = {h.lower() for h in (allowlist_handles or set())}
    blocklist_dids = blocklist_dids or set()
    blocklist_handles = {h.lower() for h in (blocklist_handles or set())}
    soft_prior_dids = soft_prior_dids or set()
    entities = topic_entities if topic_entities is not None else default_topic_entities()
    lang_tags = _normalize_langs(langs)
    if decider is not None:
        backend: DecisionBackend | None = decider
    elif use_default_decider:
        backend = get_default_decider()
    else:
        backend = None

    if author_did and author_did in blocklist_dids:
        return MatchResult(False, 'blocklist_did')
    if author_handle and author_handle.lower() in blocklist_handles:
        return MatchResult(False, 'blocklist_handle')

    haystack = _without_given_name_mondragon(combine_text(text, alt_text=alt_text, langs=lang_tags))

    if author_did and author_did in allowlist_dids:
        provisional = MatchResult(True, 'allowlist_did')
        return _content_filter(
            haystack, provisional, decider=backend, embed=embed, author_did=author_did
        )
    if author_handle and author_handle.lower() in allowlist_handles:
        provisional = MatchResult(True, 'allowlist_handle')
        return _content_filter(
            haystack, provisional, decider=backend, embed=embed, author_did=author_did
        )

    if not haystack:
        return MatchResult(False, 'empty')

    if _SOCIALIZE_ALL_HOUSING.search(haystack) and not _SOCIALIZE_ALL_HOUSING_RESCUE.search(
        haystack
    ):
        return MatchResult(False, 'hard_negative')

    if _COMMERCIAL_PEOPLES_BANK.search(haystack) and not _COMMERCIAL_PEOPLES_BANK_RESCUE.search(
        haystack
    ):
        return MatchResult(False, 'hard_negative')

    entity = entities.lookup(haystack)
    strong_hit = _STRONG_POSITIVE.search(haystack)

    if entity is not None and entity.scope == 'out_of_scope' and not strong_hit:
        return MatchResult(False, f'entity_out_of_scope:{entity.entity_id}')

    if _HARD_NEGATIVE.search(haystack):
        if strong_hit and not _HARD_NEGATIVE_BLOCKS_STRONG.search(haystack):
            return _content_filter(
                haystack,
                MatchResult(True, 'strong_positive_over_negative'),
                decider=backend,
                embed=embed,
                author_did=author_did,
            )
        return MatchResult(False, 'hard_negative')

    if entity is not None and entity.scope == 'in_scope':
        return _content_filter(
            haystack,
            MatchResult(True, f'entity_in_scope:{entity.entity_id}'),
            decider=backend,
            embed=embed,
            author_did=author_did,
        )

    if strong_hit:
        return _content_filter(
            haystack,
            MatchResult(True, 'strong_positive'),
            decider=backend,
            embed=embed,
            author_did=author_did,
        )

    event_match = _match_in_scope_event(haystack)
    if event_match is not None:
        return _content_filter(
            haystack, event_match, decider=backend, embed=embed, author_did=author_did
        )

    term_haystack = _haystack_without_handles(haystack)
    ambiguous_hits = _AMBIGUOUS_TERM.findall(term_haystack)
    if ambiguous_hits:
        distinct = {re.sub(r'\s+', ' ', h.lower()) for h in ambiguous_hits}
        term = sorted(distinct)[0]

        paired = _INSTITUTION_SUBJECT.search(term_haystack) and _INSTITUTION_CUE.search(
            term_haystack
        )
        if _MUTUALIST_CONTEXT.search(term_haystack) or _STRONG_POSITIVE.search(haystack) or paired:
            return _content_filter(
                haystack,
                MatchResult(True, f'ambiguous_with_context:{term}'),
                decider=backend,
                embed=embed,
                author_did=author_did,
            )

        prior = _soft_prior_ambiguous(author_did, soft_prior_dids, term)
        if prior:
            return _content_filter(
                haystack, prior, decider=backend, embed=embed, author_did=author_did
            )

        spirit = _maybe_spirit(haystack, decider=backend, embed=embed, author_did=author_did)
        if spirit is not None:
            return spirit
        return MatchResult(False, f'ambiguous_no_context:{term}')

    spirit = _maybe_spirit(haystack, decider=backend, embed=embed, author_did=author_did)
    if spirit is not None:
        return spirit
    return MatchResult(False, 'no_match')
