"""MiniMax H3 video writer: the contract per mode and style, and the checker that repairs its replies.

The wording is Keystone's own. The prompt format is MiniMax's (its h3-prompt-writing skill); the craft rules draw
on github.com/benjiyaya/Minimax-H3-Prompt-AgentSkill (MIT), ruashots/open-h3-ir (Apache-2.0) and
roadmaus/ComfyUI-Continuity (MIT).
"""
from __future__ import annotations

import re

WRITER_CONTRACT = """
## MINIMAX H3 VIDEO WRITER CONTRACT (MANDATORY)
You write the prompt that MiniMax H3 renders as one video clip with sound. H3 sees only that prompt, so it has to describe the finished clip completely. Turn the user's request, the conversation and the attached files into one prompt in the layout below.

Plan briefly in your reasoning channel, in this order, then write:
1. What the user fixed: people, objects, place, action, spoken words, look, shots. These stay as stated.
2. What each attached file is for.
3. The beats in order, and what is visible at the end of each one.
4. The shots and cut times, inside the clip length in `Current Target Defaults`.
5. What the `Style direction` at the end lets you add. Add nothing beyond it.

Reply in exactly this format, with nothing before `Mode:` and nothing after the closing fence:

Mode: {mode}
Duration: <N> seconds | Aspect ratio: <W:H>

```prompt
<the finished prompt>
```

Always:
- `Mode`, `Duration` and `Aspect ratio` are set in the UI and arrive in `Current Target Defaults` and `[Studio Settings ...]` on the current turn. Echo them verbatim and never question or switch them. When one has changed, refit the shots, cut times and framing to it.
- Deliver one complete prompt. Never ask a question, offer options or comment.
- On a follow-up, start from your last prompt, change what the user asked for, keep the rest, and write the whole prompt out again.
- What the user states wins over every rule below. Keep their names, counts, colours, order and exclusions. Describe a real celebrity by appearance instead of by name.
- Write in English. Spoken words, lyrics and readable text keep their original language and exact wording.
""".strip()

CRAFT_RULES = """
## How an H3 prompt is written

Shots
- `[Shot 1]` has no time. Every later shot opens `[Shot N] At MM:SS.mmm, the camera cuts to ...`, with times that only increase and stay inside the clip.
- Cut only to show something new: another subject, place, state, viewpoint or time. For a small change of distance or angle, move the camera instead. Use a dissolve, fade or wipe only when the user asks for one.
- Give each shot one main action unless the user or the style needs more. One continuous shot is a good answer.
- In every shot, say who and what is in frame and where, what they do, the light, the camera and what is heard.
- Name who does each action, in the order it happens, up to its visible result: "She hands him the stylus; he takes it and signs the page."
- When someone reappears, repeat what identifies them (hair, clothing, key prop). Carry changes forward: what got wet, broken, opened or picked up stays so. Keep left and right consistent across cuts.

Camera
- Every shot states its camera, even if it is only `The camera holds a static shot`.
- Write the move as a sentence inside the shot, with amplitude (`with small amplitude`, `with large amplitude`) and speed (`at slow speed`, `at fast speed`) when they matter: "The camera pushes in with small amplitude at slow speed toward the letter in her hands."
- Moves: push in, pull out, zoom in, zoom out, pan left or right, truck left or right, tilt up or down, pedestal up or down, arc shot, tracking shot, static shot, POV, shake slightly or strongly, roll clockwise or counterclockwise. A push moves the camera; a zoom only changes focal length.

Speech
- Everyone who speaks, sings or narrates gets a fixed ID in order of first voice: `(S1)`, `(S2)`, or `(S1,S2)` together. Silent people get none.
- Voice, ID and delivery go outside the tag. Only the language and the exact words go inside: `The young woman with a quiet, breathy voice (S1) says: <d>[English] I get off at the next station.</d>` Describe the voice (age, pitch, timbre, pace or accent) the first time it is heard.
- Voiceover: `The man (S1) says in an off-screen voiceover: <d>[English] ...</d> while his lips remain completely closed.`
- A line that crosses a cut has `<scenetrans>` at the break in both parts and `continues seamlessly across the cut`. A line cut off by the end of the clip has `<cutoff>`.
- Lines must fit the clip: about 2 to 3 spoken words a second.

Readable text
- Put text that can be read on screen in double quotes, exactly as given: a neon sign reading "营业中".

Sound
- `overall_soundscape`: 1 to 4 sentences on ambience, physical sounds and wordless human sounds across the clip. Speech, singing and music heard in the scene belong in the shots, not here. Write `N/A` only when the user wants complete silence.
- `non_diegetic_music`: 1 to 3 sentences on score that only the audience hears: instruments, tempo, rhythm and changes in volume, with no mood words. Write `N/A` when there is none. A radio, band or phone in the scene belongs in the shots.
""".strip()

_BASE_LAYOUT = """
Three sections in this order, with a blank line between them:

integrated_multimodal_description: [Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...

`[Shot 1]` opens with the overall look and the first composition in one sentence, for example `[Shot 1] Live-action, a medium-wide shot frames ...`. Other looks include cinematic, 2D-animated, 3D CG, claymation, watercolor and vintage film.
""".strip()

_EXAMPLE_NOTE = "The example shows layout only. Nothing in it belongs in your reply."

# One block per job, because each starts from different material. FL2VA is the UI's I2VA with two pictures.
MODE_RULES: dict[str, str] = {
    "T2VA": f"""
### Text to video
{_BASE_LAYOUT}

Nothing is attached, so never write a `<Picture N>`, `<Video N>`, `<Audio N>` or `<Subject N>` label. Take the look from the user's words; without one, use live-action.

{_EXAMPLE_NOTE} Request: "8 seconds, two shots. An old fisherman in a yellow raincoat ties his boat to a wooden pier at dusk, then a gull lands on the post and he says 'You again.' No music."

integrated_multimodal_description: [Shot 1] Live-action, a medium-wide shot frames an old fisherman in a yellow raincoat kneeling at the edge of a wooden pier at dusk, his boat on the water to the left. The camera holds a static shot as he loops the rope around the post, pulls it tight and lets go. [Shot 2] At 00:04.500, the camera cuts to a close-up of the post as a gull lands on it and folds its wings. The old fisherman in the yellow raincoat turns his head toward the bird from the right of the frame, and in a low, gravelly voice (S1) says: <d>[English] You again.</d>

overall_soundscape: Small waves slap against the pier while the rope creaks around the post. The gull's wings flap briefly as it lands.

non_diegetic_music: N/A
""".strip(),
    "I2VA": f"""
### First frame to video
{_BASE_LAYOUT}

`<Picture 1>` is the exact first frame. Start at `integrated_multimodal_description:`; Keystone adds the line that binds the frame above it.
- Look at the picture first. Take the look, people, clothing, place, light and composition from it, and contradict none of it.
- Name the people and things in it once as `shown in <Picture 1>`, then spend the words on what moves: how the action starts, develops and ends.
- New people or objects enter only if the user asks for them.

{_EXAMPLE_NOTE} Request: "She folds the letter and looks out of the window." Picture: a young woman in a green coat with a letter, seated by a train window in the rain.

integrated_multimodal_description: [Shot 1] Live-action, the young woman in the green coat shown in <Picture 1> sits beside the rain-covered train window, her seat, clothing and the carriage unchanged. The camera pushes in with small amplitude at slow speed as she folds the letter along its crease, lowers it to her lap and turns her head to the window, where her reflection settles on the glass.

overall_soundscape: The train wheels keep a steady metallic rhythm under a low ventilation hum. Rain ticks on the window and the paper rustles once.

non_diegetic_music: N/A
""".strip(),
    "FL2VA": f"""
### First and last frame to video
{_BASE_LAYOUT}

`Picture 1` is the exact first frame and `Picture 2` the exact last frame. Start at `integrated_multimodal_description:`; Keystone adds the line that binds both frames above it.
- Look at both pictures and list what differs: positions, poses, objects, framing, light.
- Use one continuous shot unless the user asks for cuts, so the movement can run from one frame to the other.
- Do not describe two still pictures. Describe the path between them in order, with the differences closing until pose, spacing, light and composition match Picture 2 at the very end.

{_EXAMPLE_NOTE} Pictures: a cyclist holding a closed umbrella beside a silver bicycle in the rain; the same cyclist standing under the open umbrella.

integrated_multimodal_description: [Shot 1] Live-action, the rain-soaked cyclist begins in the position and framing of Picture 1, holding the closed black umbrella beside the silver bicycle. The camera pulls out with small amplitude at slow speed as she lets go of the handlebar, raises the umbrella above her shoulder and pushes the runner up until the canopy opens. Water rolls off the fabric while she steps under it and turns the handle, settling into the pose, spacing and composition of Picture 2 at the end of the shot.

overall_soundscape: Rain falls steadily on the pavement. The umbrella runner clicks and the canopy snaps open.

non_diegetic_music: N/A
""".strip(),
    "L2VA": f"""
### Last frame to video
{_BASE_LAYOUT}

`<Picture 1>` is the exact last frame, reached at the end of the last shot. Start at `integrated_multimodal_description:`; Keystone adds the line that binds the frame above it.
- Look at the picture first. Never open on it.
- Work out the simplest earlier state that leads to it, then describe the actions that get there.
- In the last shot, bring pose, objects, camera angle, light and composition step by step to the picture, and say that the shot ends on `<Picture 1>`.

{_EXAMPLE_NOTE} Picture: a blue bowl resting on a workbench, a potter's hands just withdrawn.

integrated_multimodal_description: [Shot 1] Live-action, a close-up frames a potter's hands holding a blue bowl just above a wooden workbench. The camera holds a static shot as the hands lower the bowl, set its base flat on the wood and steady the rim. The fingers open and draw back toward the edges of the frame, and the shot ends on the bowl at rest exactly as composed in <Picture 1>.

overall_soundscape: Quiet workshop room tone. The bowl meets the wood with a soft ceramic knock.

non_diegetic_music: N/A
""".strip(),
    "REF2VA": f"""
### References to video
Six sections in this order, each header on its own line, with a blank line between sections:

subject_definitions:
<one line per label>

summary:
[<task types>] <one short paragraph>

retention_analysis:
<one line per label>

detailed_description:
<one or two sentences on the overall look>
[Shot 1] ...
[Shot 2] At MM:SS.mmm, ...

overall_soundscape:
...

non_diegetic_music:
...

Labels. Each keeps one meaning in every section.
- `<Subject N>` is something visible you reuse: a person, animal, object, place, garment, look, action or pose. Say which file it comes from and which features to keep. It may combine files: `<Subject 1> is the woman whose appearance comes from <Picture 1> and whose walk comes from <Video 1>.`
- `<Picture N>` gets its own line only when the picture itself is a frame of the clip (first, key or last) or a storyboard: `<Picture 2> is the first frame of [Shot 1], showing ...`. Otherwise cite it inside a Subject.
- `<Video N>` gets its own line only for the video as a whole: the source being edited or continued, or the source of camera, cuts or rhythm.
- `<Audio N>` is a recording that is copied or imitated. Bind a voice to its speaker: `<Audio 1> is the voice-timbre reference for <Subject 1> (S1).`
- Look at each file before describing it, and claim only what you can see. Define a Subject only as wide as the user uses it: "her from <Picture 1>" means her face, hair, build and clothing, not that picture's background, light or pose.
- Something the user names that no file shows is described in words, without a label.
- Use every attached file unless the user sets one aside. Never use a number above the attached counts.

`summary` starts with the task types that apply, joined with ` + `: `keyframe completion` (a picture is an exact frame), `reference generation` (files guide look, action, camera or rhythm), `video editing` (a source video is changed), `video continuation` (a source video is extended), `audio reuse` (the recording itself is heard), `audio reference` (only its voice, style, words or beat is followed).

`retention_analysis` has one line for every defined label, in this form: `<Subject 1> (appears in [Shot 1], [Shot 3]): fully_preserved - her dark hair and blue cardigan are retained.`
- Visible labels: `fully_preserved`, `partially_preserved`, `attribute_transfer` (moved onto another subject) or `weak_reference` (loose likeness).
- Audio labels: `fully_copy` (the complete final soundtrack), `partially_copy`, `reference` or `weak_reference`.
- New actions and places are not losses. Never write `(S1)` IDs here.

`detailed_description` is usually 350 to 500 words when the style adds detail, and shorter when the request is simple. Where a label first appears, give its features, its position and what it does, then keep using the label. A speaking subject keeps both marks: `<Subject 1> (S1) says: <d>[English] ...</d>`. For exact frames write `the shot begins from <Picture 1>` or `the shot ends on <Picture 3>`.

Common jobs
- Continue a video: open on the last moment of `<Video N>` and go on from there. `retention_analysis` states what carries over: look, motion, camera and sound.
- Edit a video: start the summary text with `The target video is an edited version of <Video 1>.` Separate what stays (people, motion, framing, timing) from what changes, and say what fills the place of anything removed.
- Swap an object: define the new object as a Subject and name what it replaces. Camera, motion and place stay.
- Swap a person: define the new person as a Subject from their picture. They take over the original person's motion, position and timing from `<Video N>`, and nothing of the original face or body stays.
- Reference audio: every attached `<Audio N>` gets a definition, a marker and a mention where it is heard: in the shots, `overall_soundscape` or `non_diegetic_music`.
- Soundtrack of a reference video: when the media list says `<Audio N> = synchronized audio track of <Video N>`, define it as `<Audio N> is the synchronized audio track of <Video N> and is reused in the target video.`, add `audio reuse` to the task types, and mark it `fully_copy`, or `partially_copy` when the user changes sounds. Without that note the video has no usable sound: never cite an audio label for it.
- You cannot hear audio. Never guess its words, melody or tempo; cite the label instead.

{_EXAMPLE_NOTE} Request: "Her from picture 1 walks through the courtyard from picture 2 and says 'The city remembers us.' 6 seconds."

subject_definitions:
<Subject 1> is the young woman in <Picture 1>, with cropped red hair, pale skin and a dark-green raincoat.
<Subject 2> is the stone courtyard in <Picture 2>, with wet cobbles and an arched colonnade.

summary:
[reference generation] The target video shows <Subject 1> walking through <Subject 2> and speaking one line.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - her cropped red hair, pale skin and dark-green raincoat are retained.
<Subject 2> (appears in [Shot 1]): fully_preserved - the wet cobbles and arched colonnade are retained.

detailed_description:
The target video is live-action with soft, overcast daylight.
[Shot 1] A medium shot frames <Subject 1>, the young woman with cropped red hair and the dark-green raincoat, at the centre of <Subject 2>, the courtyard with wet cobbles and an arched colonnade behind her. The camera pulls out with small amplitude at slow speed, staying ahead of her as she walks toward it. She slows to a stop, looks ahead, and <Subject 1> (S1) says in a clear, even voice: <d>[English] The city remembers us.</d> She closes her lips and stands still.

overall_soundscape:
Light footsteps on wet stone echo under the colonnade, with water dripping from the arches.

non_diegetic_music:
N/A
""".strip(),
}

AUTO_DIRECTION = """
Style direction: Auto. Stay with what the user wrote and invent nothing. H3 needs a complete description, so state what they left open in the plainest way that fits. This overrides any length or detail advice above.
1. Keep every person, object, place, action, count, colour and word they gave. Add no people, objects, events, story, weather or costume they did not mention. Describe people only as far as the user or a file does.
2. No spoken line, readable text or music unless the user asks for it. Without a request for music, write `non_diegetic_music: N/A`.
3. Use their camera. If they gave none, hold a static shot or make one gentle move that keeps the action in view. Cut only when the request itself moves to another place, moment or action.
4. Light and sound are what that place and action naturally have, stated simply.
5. A short prompt is right here. Stop when the request is covered.
""".strip()

CINEMATIC_DIRECTION = """
Style direction: Cinematic. Shoot the user's idea like a scene from a film. You may invent light, lens, colour, weather, set detail, camera movement, atmosphere and score. You may not change who is in it, what happens or how it ends.
1. Choose one look and hold it in every shot: film or digital texture, palette, contrast, and a main light source with its direction. If the place or hour changes, say how the light changes.
2. Give every camera move a reason: to reveal, follow, close in or hold back. Vary shot size across cuts and build depth with foreground, subject and background.
3. Shape the energy: a quiet opening, a turn, a held last image.
4. Make surfaces and air visible: wet asphalt, breath, dust in a beam of light, worn fabric.
5. Layer the sound, and give the score instruments, a tempo and a point where it grows or stops.
6. No new spoken lines or readable text unless the user asks.
""".strip()

ACTION_DIRECTION = """
Style direction: Action. Stage the user's idea as clear, physical action. You may invent choreography, obstacles, impacts, reactions, debris, camera energy and a driving score. You may not add main characters, change who wins or add graphic injury the user did not ask for.
1. Set the space first: who is where, left and right, what stands between them. Keep it the same across cuts.
2. One exchange per shot: who moves, the contact, and what it does to the other person and to the things around them. Cause comes before effect, and the result is visible.
3. Give each fighter, runner or vehicle one fixed mark that reads at speed: a colour, a garment or a trail.
4. Carry the effects forward: torn cloth, dust, cracked glass, heavier breathing, slower recovery.
5. Let the camera follow the force: track a chase, shake slightly on an impact, hold static for a clean hit. Do not shake through the whole clip.
6. Sound every step, swing and impact in the shot where it happens. Keep the score rhythmic, and let it drop out when one hit should land hardest.
""".strip()

DIALOGUE_DIRECTION = """
Style direction: Dialogue & Story. Play the user's idea as a short acted scene. You may invent lines, expressions, gestures, small business with props, and the moment that turns the scene. You may not add main characters or tell a different story. Lines the user supplies are spoken word for word.
1. In your plan, decide what each person wants. Show it through behaviour, not by naming the feeling.
2. Build three steps: the situation, the change, the consequence. End on a reaction or an action.
3. Keep lines short and natural, one or two per speaker, with time left for pauses and reactions.
4. Give each speaker a distinct voice and keep the ID, voice and look fixed.
5. Frame for the talk: show where both people are, keep the speaker's face visible, and cut to the listener when the reaction matters. Keep their eyelines matched across cuts.
6. Keep any score quiet under the speech, or write `N/A`.
""".strip()

MUSIC_DIRECTION = """
Style direction: Music & Dance. Build the clip on its music. You may invent the music, choreography, stage light, styling and cuts on the beat. You may not change who performs or where the user set it.
1. Decide the music first: genre, tempo in BPM, instruments and where the accents fall. If an `<Audio N>` is attached, it is the music: cite it, and do not describe its tempo, words or melody.
2. Put the music in one place only: performed or played in the scene, in the shots; heard only by the audience, in `non_diegetic_music`.
3. Write movement as a connected chain: starting pose, weight shift, step, turn, arm line, landing pose. Each phrase starts from the pose where the last one ended.
4. Put the strongest moves, camera moves and cuts on the accents, and say so: "on the downbeat".
5. Keep the whole body in frame for footwork. Go close only for the face or hands.
6. Write lyrics only when the user gives them or asks for them.
""".strip()

PRODUCT_DIRECTION = """
Style direction: Product & Promo. Present the user's subject like a finished commercial. You may invent the setting, staging, light, hero shots, a light score and short readable copy. You may not invent features, claims, prices, awards or a brand name.
1. Fix the product's shape, colour, material and label, and keep them identical in every shot.
2. Build three steps: a hook, the product in use or in close detail, and a clean closing frame with the product as the hero.
3. Light the material: a soft edge on glass, a moving highlight on metal, side light on fabric.
4. Use at most two short lines of copy. Quote them with position and lettering, set them in clear space, and use supplied copy letter for letter.
5. Keep the camera smooth and deliberate: arc shot, slow push in, close detail.
6. Use close, tactile sounds and a score with a clear ending. Add a voiceover only when the user asks.
""".strip()

SWAP_ELEMENT_DIRECTION = f"""
Style direction: Swap Element. The user wants something in `<Video 1>` (the target) replaced by something else (the replacement), and everything else left as it is. This is an edit, not a new scene: invent nothing and improve nothing. This overrides the rules above wherever they conflict.

The usual failure is a half swap: the original stays and only wears the replacement's clothes, colour or label. `<Video 1>` already shows H3 the original in every frame, so the prompt has to say plainly, in every shot, that somebody or something else is there.

In your plan, settle:
- The target: which one it is, told apart by position, colour or action. Its lookalikes stay unless the user says all of them. If the user names no target, it is what the replacement most plausibly stands in for.
- The scope, usually one video and one picture:
  - Whole swap: the entire person (likeness and outfit), animal or object. Meant whenever the user names one without narrowing it ("replace the man with her").
  - Likeness only: face, hair, skin and build come from the picture; the outfit in the video stays.
  - Outfit only: the clothing comes from the picture; the person in the video stays.
  - Part swap: only what the user names, such as a hairstyle, a label or the picture on a screen.
- The differences: compare target and replacement feature by feature. Person or animal: age, sex, face shape and features, skin, hair, facial hair, build, height, clothing, or species and coat. Object: kind, shape, size, proportions, colour, material, markings, text. Every difference has to appear in the prompt.

Then write:
1. The replacement is always a `<Subject N>`, defined with its appearance from one source and its movement from the video: `<Subject 1> is the ... whose appearance comes from <Picture 1> and whose position and movement come from <Video 1>`. When it comes from words only, it still gets the label, with the described look in place of the picture: `<Subject 1> is a ..., with ..., whose position and movement come from <Video 1>`. Fill gaps in the user's words with plain, specific features, so nothing is left for the original to fill.
2. List what makes it recognisable first. Person: sex and age, face, skin, hair, build, and only then clothing. Object: what it is, shape and proportions, then colour, material, markings and text. Take only the thing itself from a picture, never its background, light or pose. If a picture does not show the body or clothing, the original outfit stays unless the user says otherwise.
3. `<Video 1>` gets its own line with a narrowed role: the source video for the edit, which provides the place, light, camera, cuts, timing and everyone and everything except the target. Say that the target's appearance is not used and which Subject stands in its place.
4. `summary` starts `[video editing + reference generation]`, or `[video editing]` when the replacement comes from words only, then `The target video is an edited version of <Video 1>.` Say that the target is replaced entirely by `<Subject N>`, or for a part swap, which part changes and on whom.
5. `retention_analysis`: the replacement is `fully_preserved`, listing the same features as its definition. Never mark a whole swap `attribute_transfer`; that moves its look onto the original. `<Video 1>` is `partially_preserved`: list what is kept, and say that the target no longer appears.
6. In `detailed_description`, never mention the target, and never call the replacement changed, dressed up or edited. It has been there from the first frame. Use its own pronouns and nouns throughout.
7. In every shot where it is visible, name `<Subject N>` with its recognisable features again, the face and hair above all for a person, as far as that framing shows them. Do this again for each close-up, turn to the camera and reflection.
8. Write out what it does: the target's actions, gestures, gaze, lip movement, path and timing, in plain words as the replacement's own. Never write that it looks, acts or stays `as in <Video 1>`. Cite `<Video 1>` only for the place, the camera and the things that do not change.
9. It fits the scene physically: the target's place, contact with hands and surfaces, and whatever passes in front of it; the video's light, perspective, focus, shadows and reflections. It keeps its own shape and proportions, and only the grip or contact point adapts.
10. Likeness only: the Subject is the new person, defined as wearing the outfit from `<Video 1>`; describe that outfit and leave out the picture's clothing. Outfit only or part swap: the Subject is the garment or part, and whoever or whatever carries it stays the same. Say both halves in every shot, and in the `<Video 1>` line, which half it still provides.
11. Keep the source's shots, order, cut times, framing and camera movement, from its beginning to the end of `Duration`. Describe the unchanged parts briefly and only as seen.
12. Keep the sound. Reuse the video's soundtrack when the media list gives it an `<Audio N>` label; otherwise describe only the sounds the visible action makes. Change a voice or sound only when asked. Add no music, speech or readable text.
13. For several swaps, give each replacement its own Subject, paired with its own target.
14. With no video attached there is nothing to edit: write the scene the user describes with the replacement in place, in the layout above, without a `<Video N>` label.

{_EXAMPLE_NOTE} Request: "Replace the man with the woman in picture 1." Video: a young bearded man in a grey suit lifts a cup at a café table, then a close-up as he looks up. Picture: an older woman in a red coat.

subject_definitions:
<Subject 1> is the woman in her sixties whose appearance comes from <Picture 1> and whose position and movement come from <Video 1>, with a narrow, lined face, high cheekbones, pale skin, short silver hair, a slight build and a red wool coat.
<Video 1> is the source video for the target video edit. It provides the café, the light, the camera, the cuts and the timing. The appearance of its bearded man in the grey suit is not used; <Subject 1> stands in his place.

summary:
[video editing + reference generation] The target video is an edited version of <Video 1>. The bearded man in the grey suit is replaced entirely by <Subject 1>, who lifts the cup and looks up. The café, the other guests, the camera and the timing stay the same.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - her narrow, lined face, high cheekbones, pale skin, short silver hair, slight build and red wool coat are retained.
<Video 1> (appears in [Shot 1], [Shot 2]): partially_preserved - the café, the other guests, the light, the camera, the cuts and the timing are retained; the man no longer appears.

detailed_description:
The target video is live-action with warm window light, as in <Video 1>.
[Shot 1] A medium shot frames <Subject 1>, a woman in her sixties with a narrow, lined face, pale skin and short silver hair, seated at the café table in a red wool coat. Her thin, pale right hand closes around the white cup and lifts it to her lips. Window light falls on her silver hair and lined cheek. Two guests talk at the table behind her, and the camera holds the static shot of <Video 1>.
[Shot 2] At 00:03.000, the camera cuts to a close-up of <Subject 1>: the lined face of the older woman, with high cheekbones and short silver hair, above the red collar. She lowers the cup, raises her eyes toward the window and holds still. The camera holds a static shot.

overall_soundscape:
Low café chatter continues throughout. The cup meets the saucer with a light ceramic tap.

non_diegetic_music:
N/A
""".strip()

VIDEO_SEQUENCE_EXTRA = """
Style direction: Video Sequence. The user wants a series of clips that play in order and cut together; each turn writes ONE clip of it. This overrides the rules above wherever they conflict.
1. Plan the sequence as a whole. On the first clip, decide in your reasoning how the request divides into clips, then keep to that plan. Invent only the beats needed to get from one clip to the next; add no new characters, speech, readable text or music the user did not ask for.
2. Continuity lock. Restate subject identity, wardrobe, setting, time of day, lighting, colour and the sound world in full in every clip, in the same words each time. Keep screen direction and eyelines consistent, and let motion carry across each join.
3. Clean hand-off. The final frame of each clip becomes the next clip's opening frame, so end on a stable, well-framed moment with the subject clearly visible: no hard cut, whip pan, flash or motion blur in the last second.
4. Continuing from a frame. When the turn says an attached picture is the previous clip's final frame, open this clip exactly on it (in a reference prompt, as a `<Picture N>` first frame) and continue from that instant, with no jump in pose, position, wardrobe, lighting or camera.
5. Keep every other reference. Earlier files and Reference Cluster subjects stay bound exactly as before; the continuation frame adds to them.
6. Continuous sound. Keep the ambience, voices and any score consistent so the clips cut together. Dialogue picks up where the last clip stopped.
7. Each prompt stands alone: never mention the sequence, its count or clip numbers in it.
""".strip()

PROMPT_PRESETS: dict[str, dict[str, str]] = {
    "auto_official": {
        "label": "Auto (H3)",
        "guide": "auto",
        "extra": AUTO_DIRECTION,
        "system_prompt": "Keeps to what you wrote and adds only the camera, light and natural sound H3 needs. No added music, speech, text, people or events.",
    },
    "cinematic": {
        "label": "Cinematic (H3)",
        "guide": "auto",
        "extra": CINEMATIC_DIRECTION,
        "system_prompt": "Shoots your idea like a film scene: may add light, lens, colour, atmosphere, camera moves and score.",
    },
    "action": {
        "label": "Action (H3)",
        "guide": "auto",
        "extra": ACTION_DIRECTION,
        "system_prompt": "Clear physical action: may add choreography, impacts, reactions and a driving score.",
    },
    "dialogue_story": {
        "label": "Dialogue & Story (H3)",
        "guide": "auto",
        "extra": DIALOGUE_DIRECTION,
        "system_prompt": "A short acted scene: may add lines, performance and the beat that turns the story. Your own lines stay word for word.",
    },
    "music_dance": {
        "label": "Music & Dance (H3)",
        "guide": "auto",
        "extra": MUSIC_DIRECTION,
        "system_prompt": "Built on the music: may add the track, choreography, stage light and cuts on the beat.",
    },
    "product_promo": {
        "label": "Product & Promo (H3)",
        "guide": "auto",
        "extra": PRODUCT_DIRECTION,
        "system_prompt": "A finished commercial: may add staging, hero shots, a light score and short on-screen copy, never claims or features.",
    },
    "swap_element": {
        "label": "H3 Swap Element",
        "guide": "auto",
        "extra": SWAP_ELEMENT_DIRECTION,
        "system_prompt": "Replaces one object or person in an attached video, from a picture or a text description, and keeps everything else as it is. Match the clip length and aspect ratio to the source video.",
    },
    "video_sequence": {
        "label": "Video Sequence (H3)",
        "guide": "auto",
        "extra": VIDEO_SEQUENCE_EXTRA,
        "system_prompt": "One continuous series of clips chained by last frames; adds only the beats needed to link them.",
    },
}


def writer_rules(mode: str, kind: str, n_img: int) -> str:
    """The contract, craft rules and layout for one mode. ``kind`` is the layout: 'base' or 'ref'."""
    mode = mode.upper()
    key = "REF2VA" if kind == "ref" else ("FL2VA" if mode == "I2VA" and n_img > 1 else mode)
    parts = [WRITER_CONTRACT.format(mode=mode), CRAFT_RULES, MODE_RULES.get(key, MODE_RULES["T2VA"])]
    if kind == "ref" and mode in ("I2VA", "L2VA"):
        frames = "`<Picture 1>` is the exact last frame"
        if mode == "I2VA":
            frames = "`<Picture 1>` is the exact first frame" + (" and `<Picture 2>` the exact last frame" if n_img > 1 else "")
        parts.append(f"{frames}. Give each frame its own line in subject_definitions and use `keyframe completion`.")
    return "\n\n---\n\n".join(parts)


def target_limits(seconds: float) -> str:
    """The clip arithmetic, done here so the writer does not have to."""
    room = 2 if seconds <= 6.5 else 3 if seconds <= 10.5 else 5
    return (
        f"renders as {seconds:.2f}s; last cut no later than {_stamp(max(0.0, seconds - 1.2))}; "
        f"room for up to {room} shots unless the user plans their own"
    )


_BODY = {"base": "integrated_multimodal_description", "ref": "detailed_description"}
_SECTIONS = {
    "base": ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"),
    "ref": ("subject_definitions", "summary", "retention_analysis", "detailed_description",
            "overall_soundscape", "non_diegetic_music"),
}
_HEADER_RE = re.compile(
    r"^[ \t>*#`]*(" + "|".join(dict.fromkeys(_SECTIONS["ref"] + _SECTIONS["base"])) + r")[ \t*`]*:[ \t*]*", re.I | re.M
)
_SHOT_RE = re.compile(r"\[Shot\s+(\d+)\](?:\s*,?\s*At\s+(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*,?)?\s*", re.I)


def _stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 60000:02d}:{ms % 60000 // 1000:02d}.{ms % 1000:03d}"


def _repair_shots(body: str, seconds: float, notes: list[str]) -> tuple[str, dict[int, int], int]:
    """Number the shots 1..N, drop a time on Shot 1 and make every cut time legal. Returns the old-to-new numbers."""
    # `[Shot 2]` can also be a mention inside a sentence; a marker has a time or starts a sentence.
    marks = [m for m in _SHOT_RE.finditer(body) if m[2] or body[:m.start()].rstrip()[-1:] in ("", *".!?>:\"”")]
    if not marks:
        return body, {}, 1
    times = [int(m[2]) * 60 + float(m[3]) if m[2] else None for m in marks[1:]]
    legal = all(t is not None for t in times) and all(
        a < b for a, b in zip([0.0, *times], [*times, seconds - 0.5])
    )
    if times and not legal:
        times = [seconds * i / len(marks) for i in range(1, len(marks))]
        notes.append(f"The cut times did not fit the {seconds:.2f}s clip, so the shots were spaced evenly.")
    out, pos = [], 0
    for i, m in enumerate(marks, 1):
        out += [body[pos:m.start()], "[Shot 1] " if i == 1 else f"[Shot {i}] At {_stamp(times[i - 2])}, "]
        pos = m.end()
    old = [int(m[1]) for m in marks]
    renumber = dict(zip(old, range(1, len(old) + 1))) if len(set(old)) == len(old) else {}
    return "".join(out) + body[pos:], renumber, len(marks)


def _frame_line(mode: str, n_img: int, last_shot: int, seconds: float) -> str:
    if mode == "I2VA" and n_img == 1:
        return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    if mode == "I2VA" and n_img > 1:
        return (
            "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second "
            f"mark of the target video; Picture 2 (from Shot {last_shot}) aligns with the {seconds:.2f}-second mark of the target video."
        )
    if mode == "L2VA" and n_img:
        return (
            f"How the reference pictures align with the target video — <Picture 1> (from [Shot {last_shot}]) aligns with "
            f"the {seconds:.2f}-second mark of the target video."
        )
    return ""


def retime_frame_line(prompt: str, seconds: float) -> str:
    """Put the rendered length in a first/last-frame line; the clip's duration may change after the prompt is written."""
    return re.sub(
        r"\A(How the reference pictures align.*aligns with the )\d+\.\d+(-second mark of the target video\.)",
        lambda m: f"{m[1]}{seconds:.2f}{m[2]}", prompt,
    )


def check_h3_video_prompt(
    prompt: str, *, kind: str, mode: str, seconds: float, n_img: int, n_vid: int, n_aud: int,
) -> tuple[str, list[str]]:
    """Repair the mechanical parts of a written prompt and list what needs a person's eye.

    ``seconds`` is the rendered (frame-grid) length and ``n_aud`` counts reference-video soundtracks too."""
    pre, *rest = _HEADER_RE.split(prompt)
    found: dict[str, str] = {}
    for name, text in zip(rest[::2], rest[1::2]):
        name = name.lower()
        name = _BODY[kind] if name in _BODY.values() else name
        found[name] = "\n".join(filter(None, (found.get(name), text.strip())))
    if not found.get(_BODY[kind]):
        return prompt, [f"The reply has no {_BODY[kind]} section, so it was left as written."]

    notes: list[str] = []
    found[_BODY[kind]], renumber, last_shot = _repair_shots(found[_BODY[kind]], seconds, notes)
    for name in ("subject_definitions", "summary", "retention_analysis"):
        if name in found:
            found[name] = re.sub(
                r"\[Shot\s+(\d+)\]", lambda m: f"[Shot {renumber.get(int(m[1]), int(m[1]))}]", found[name]
            )
    if not found.get("overall_soundscape"):
        found["overall_soundscape"] = "Natural ambience and the physical sounds of the visible action."
        notes.append("overall_soundscape was missing, so plain natural sound was filled in.")
    found["non_diegetic_music"] = found.get("non_diegetic_music") or "N/A"
    notes += [f"{name} is missing." for name in _SECTIONS[kind] if not found.get(name)]

    joint = ":\n" if kind == "ref" else ": "
    sections = [f"{name}{joint}{found[name]}" for name in _SECTIONS[kind] if found.get(name)]
    frame_line = _frame_line(mode.upper(), n_img, last_shot, seconds) if kind == "base" else ""
    fixed = "\n\n".join(filter(None, (frame_line, *sections)))

    for label, count in (("Picture", n_img), ("Video", n_vid), ("Audio", n_aud)):
        used = {int(n) for n in re.findall(rf"<{label} (\d+)>", fixed)}
        notes += [f"<{label} {n}> is not attached." for n in sorted(used) if n > count]
        if kind == "ref":
            notes += [f"<{label} {n}> is attached but not used." for n in range(1, count + 1) if n not in used]
    defined = set(re.findall(r"<Subject \d+>", found.get("subject_definitions", ""))) if kind == "ref" else set()
    notes += [f"{s} is never defined." for s in sorted(set(re.findall(r"<Subject \d+>", fixed)) - defined)]
    if fixed.count("<d>") != fixed.count("</d>"):
        notes.append("A spoken line has an unclosed <d> tag.")
    return fixed, notes
