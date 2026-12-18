# baseline_15 vs s1_check_15

Settings: experimental_i_plus_1, Base A2, qwen3.5:9b, first 15 passages; commits 785b1b9 -> da2266f.

| Measure | baseline_15 | s1_check_15 |
|---|---|---|
| passages | 15 | 15 |
| passages_with_copied_definition_wording | 2 | 0 |
| copied_runs | 3 | 0 |
| on_target | 1 | 8 |
| within_half_level | 14 | 14 |
| mean_steps_from_target | 1 | 0.4 |
| mean_abs_steps_from_target | 1 | 0.53 |
| keywords_survived | 59/60 | 59/60 |
| mean_words_per_sentence | 10.86 | 9.87 |
| mean_attempts | 2.27 | 2.33 |
| mean_warnings | 3.33 | 3.53 |
| dictionary_check_failed_in_some_attempt | 0 | 0 |
| mean_instruction_words_first_prompt | 535.7 | 379.6 |

## Per passage

| Passage | Level before | Level after | Copies before | Copies after |
|---|---|---|---|---|
| STRESS-001 | A2+ | A2 | - | - |
| STRESS-002 | B1 | A2+ | - | - |
| STRESS-003 | B1 | A2+ | - | - |
| STRESS-004 | B1 | A2+ | - | - |
| STRESS-005 | B1 | B1 | - | - |
| STRESS-006 | B1 | A2+ | - | - |
| STRESS-007 | B1 | B1+ | a small and inadequate amount; dry land with water by means | - |
| STRESS-008 | B1 | A2+ | - | - |
| STRESS-009 | B1 | A2+ | - | - |
| STRESS-010 | B1 | A2+ | - | - |
| STRESS-011 | B1 | B1 | - | - |
| STRESS-012 | B1 | B1 | the century from 1901 to 2000 | - |
| STRESS-013 | B1+ | A2+ | - | - |
| STRESS-014 | B1 | B1 | - | - |
| STRESS-015 | B1 | B1 | - | - |

## Side-by-side pairs (random seed 42)

### STRESS-011

**Source** (B2):

Every day, the human body is exposed to countless bacteria and viruses, yet most of them never make us ill. This is because the immune system works constantly to identify and destroy anything that does not belong in the body. It is a complex network of cells, tissues and chemical signals that has developed over millions of years. One of its most remarkable features is memory: once it has defeated a particular infection, it can often recognise the same threat years later and respond much faster than before. Understanding this ability is the key to understanding how modern medicine prevents many serious diseases.

When a virus enters the body for the first time, the immune system needs time to respond. Special white blood cells examine the invader and begin producing antibodies, which are proteins shaped to attach to one particular target. Once antibodies attach to a virus, they can block it from entering cells or mark it for destruction by other immune cells. This first response usually takes one to two weeks, and during that time the person may become seriously ill. Afterwards, however, some of the cells involved survive as memory cells, ready to produce the right antibodies immediately if the same virus appears again.

Vaccines take advantage of this memory without forcing people to suffer the disease itself. They contain a harmless version or part of a virus or bacterium, such as a weakened form, an inactive form or a single protein from its surface. Newer vaccines provide genetic instructions that allow the body's own cells to produce that protein for a short time. In each case, the immune system reacts as if a real infection were happening, creating antibodies and memory cells. Side effects such as a sore arm or a mild fever are signs that this training process is working.

The benefits of vaccination extend beyond the individual. When a large share of a population is immune, a disease has difficulty spreading from person to person, because most of the people it meets are protected. This effect, known as herd immunity, also protects those who cannot be vaccinated, such as newborn babies or patients with weakened immune systems. The required share depends on how infectious the disease is; for measles, it is around ninety-five percent. When vaccination rates fall below that level, outbreaks can return quickly, as several countries have discovered in recent years. Public trust is therefore just as important as scientific progress, and clear, honest communication about both the benefits and the rare risks of vaccines helps people make informed decisions for themselves and their families.

**baseline_15** (B1):

Every day, our human body meets many germs and viruses. Most of them do not hurt us. This happens because the immune system works all the time. It finds and kills things that are not inside us. It is a complicated group of cells and signs that grew over millions of years. One big part is memory. After it stops an infection, it can find the same enemy later. It answers much faster than before. Knowing this helps modern medicine stop many serious sicknesses.

When a virus enters for the first time, the system needs time to answer. Special white blood cells look at the invader. They start making antibodies. These are proteins made to stick to one special target. Once they stick to a virus, they block it from entering cells. Or they mark it for death by other immune cells. This first answer takes one or two weeks. During that time, the person may get very sick. After this, some cells stay as memory cells. They are ready to make the right antibodies fast if the same virus comes again.

Vaccines take advantage of this memory without forcing people to suffer the disease itself. They hold a safe part or copy of a germ, like a weak form, a dead form, or just one protein on its skin. Newer shots give genetic orders so body cells make that protein for a short time. In every case, the immune system reacts as if a real sickness is happening. It makes antibodies and memory cells. Side effects like a sore arm or a small fever show this training works well.

The good parts of shots go beyond one person. When many people in a group are safe from a sickness, it cannot move easily from one to another. This happens because most folks it meets are protected. This effect is called herd immunity. It also guards those who cannot get shots, like newborn babies or patients with weak immune systems. The needed amount depends on how catching the sickness is. For measles, it is about ninety-five percent. When shot rates drop below that level, big outbreaks can come back fast. Several places have seen this in recent years. Public trust is just as key as science progress. Clear and honest talk about good parts and rare risks helps people make smart choices for themselves and their families.

**s1_check_15** (B1):

Every day, our body faces many germs. Most of them do not make us sick. This happens because the immune system works all the time. It finds bad things and stops them. The immune system is a big group of parts. These parts work together to keep us safe. They have been growing for millions of years. One good thing about it is memory. If it beats a germ once, it knows it later. It can fight fast when the same germ comes back. Knowing this helps doctors stop many bad diseases. When a virus enters for the first time, the body needs time.

Special white blood cells look at the enemy. They start making antibodies. Antibodies are proteins with a special shape. They fit around one target very well. Once they hold on to a virus, they stop it. They block the germ from going into cells. Or they mark it for other cells to eat. This first fight takes about two weeks. During this time, people can feel very bad. After that, some cells stay as memory cells. They wait for the same virus to return. If it comes again, they make antibodies fast. They do not need much time now. The body is ready for the next attack.

Vaccines take advantage of this memory without making people get sick from the disease itself. They hold a safe part or copy of a germ like a virus. This part can be weak, dead, or just one protein on its skin. Newer shots give genes so body cells make that protein for a short time. In every case, the immune system reacts as if a real infection is happening. It makes antibodies and memory cells to fight later. Side effects like a sore arm or a small fever show this training works well.

The good parts of vaccination go beyond just one person. When many people in a group are safe from a sickness, it cannot spread easily. This happens because most people it meets are protected already. This effect is called herd immunity and helps those who cannot get shots. Newborn babies or patients with weak immune systems need this help too. The needed number of safe people depends on how fast the sickness catches others. For measles, we need about ninety-five percent of people to be safe. When fewer people get shots, outbreaks can come back very fast. Many countries saw this happen in recent years. Public trust is just as important as new science findings. Clear and honest talk helps families make good choices for themselves.

### STRESS-002

**Source** (B2):

Coral reefs cover less than one percent of the ocean floor, yet they support roughly a quarter of all marine species. They protect coastlines from storms, provide food for millions of people and attract tourists who bring income to small island nations. Because of this, scientists are deeply concerned about a process that has damaged reefs around the world over the last three decades. It is known as bleaching, and it can turn a colourful reef into a pale, lifeless landscape within a few weeks.

To understand bleaching, it helps to know how corals live. A coral is actually a colony of tiny animals that build a hard skeleton around themselves. Inside their tissues live microscopic algae, which use sunlight to produce sugar and share most of it with their hosts. The algae also give corals their bright colours. This partnership works well under stable conditions, but it is surprisingly fragile. When the water becomes too warm, the algae start producing harmful chemicals, and the corals respond by pushing them out of their bodies. Scientists believe that a rise of only one or two degrees above the normal summer maximum is enough to trigger this reaction. Strong sunlight and calm, clear water make the stress even greater, which explains why shallow reefs are often the first to show signs of damage during a heatwave.

Without their algae, corals lose both their colour and their main source of energy. If conditions return to normal quickly, the algae can come back and the coral may recover. However, if high ocean temperatures continue for more than a few weeks, the coral slowly starves and dies. Dead reefs are soon covered by seaweed, and the fish that depended on them for shelter and food disappear. Recovery, when it happens, can take ten years or longer.

Mass bleaching events used to be rare, but they now occur almost every few years. The Great Barrier Reef in Australia, for example, experienced severe bleaching several times since 2016. Researchers are testing ways to help, such as breeding corals that tolerate heat and replanting damaged areas by hand. These projects are valuable, but most experts agree that they cannot replace the most important solution, which is reducing the greenhouse gas emissions that are warming the oceans in the first place. Some governments have also created marine protected areas, where fishing and coastal development are limited so that reefs face fewer additional pressures. Healthy reefs with plenty of fish and clean water appear to recover faster after bleaching, although no amount of local protection can make corals immune to steadily rising temperatures.

**baseline_15** (B1):

Coral reefs cover less than one percent of the ocean floor. They help many sea animals live there. Roughly a quarter of all marine species use these places. They stop big storms from hurting land near the sea. People get food from them too. Many tourists visit these spots. This brings money to small island nations. Scientists worry about a bad process now. It has hurt reefs around the world for ten years. The name is bleaching. It can change a colorful reef fast.

A bright reef becomes pale and empty in weeks. To know this, we must see how corals live. A coral is a group of tiny animals. They build hard bones around themselves. Inside their soft parts live precise algae. These plants use sun to make sugar. They share most sugar with the host animal. The algae also give bright colors to the reef. This partnership works well when water is calm. But it breaks easily when things change. When water gets too hot, bad chemicals start. Corals push these plants out of their bodies. Scientists think a small rise in heat causes this. Just one or two degrees above summer max is enough. Strong sun and clear water make stress worse. This explains why shallow reefs show damage first. They get hurt during very hot times.

Without their algae, corals lose both their colour and their main source of energy. If conditions return to normal quickly, the algae can come back and the coral may recover. However, if high ocean temperatures continue for more than a few weeks, the coral slowly starves and dies. Dead reefs are soon covered by seaweed, and the fish that depended on them for shelter and food disappear. Recovery, when it happens, can take ten years or longer.

Mass bleaching events used to be rare, but they now occur almost every few years. The Great Barrier Reef in Australia, for example, experienced severe bleaching several times since 2016. Researchers are testing ways to help, such as breeding corals that tolerate heat and replanting damaged areas by hand. These projects are valuable, but most experts agree that they cannot replace the most important solution, which is reducing the greenhouse gas emissions that are warming the oceans in the first place. Some governments have also created marine protected areas, where fishing and coastal development are limited so that reefs face fewer additional pressures. Healthy reefs with plenty of fish and clean water appear to recover faster after bleaching, although no amount of local protection can make corals immune to steadily rising temperatures.

**s1_check_15** (A2+):

Coral reefs cover less than one percent of the ocean floor. They help many sea animals live there. This group holds about a quarter of all marine species found in water. These places guard land from big storms. They give food to millions of people everywhere. Tourists come here too. They bring money to small island nations. Because of this, scientists worry very much. A bad process has hurt reefs around the world for ten years now. It is known as bleaching. This event can change a colorful reef fast.

It turns it into a pale place in just weeks. To know about bleaching, you must know how corals live. A coral is a group of tiny animals. They build a hard shell around themselves. Inside their tissues live precise algae. These small plants use sun to make sugar. They share most of this sugar with their hosts. The algae also give corals their bright colors. This partnership works well when things are stable. But it is surprisingly easy to break. When water gets too warm, the algae start making bad chemicals. Corals push them out of their bodies then. Scientists think a rise of one or two degrees is enough. This happens above the normal summer maximum. Strong sun and clear water make stress greater. This explains why shallow reefs show damage first. They get hurt during hot weather often.

Coral reefs need special plants called algae to live. Without these algae, the coral loses its bright color. They also lose their main food source. If the water gets better fast, the algae can come back. The coral might get healthy again then. But hot ocean temperatures are a big problem. If the heat stays high for many weeks, the coral dies slowly. Dead reefs grow seaweed very quickly. Fish that lived there go away too. Getting the reef well again takes ten years or more. This is a long time to wait.

Big problems with bleaching used to be rare things. Now they happen often every few years. The Great Barrier Reef in Australia has had terrible bleaching many times since 2016. Scientists try new ways to help the reef. They breed corals that can bear hot heat. They also replant damaged spots by hand. These plans are good work. But experts say we must stop bad gases first. These gases warm the ocean water in the first place. Some governments made safe zones for the sea. Fishing and building houses there are limited now. This helps reefs face fewer new dangers. Healthy reefs with many fish and clean water heal faster after bleaching happens. Yet no local help can make coral safe from rising heat forever.

### STRESS-001

**Source** (B1+):

On a hot summer evening, the centre of a large city can be several degrees warmer than the countryside only a few kilometres away. Scientists call this difference the urban heat island, and it has become one of the most studied features of modern cities. The effect is strongest at night, when rural fields cool down quickly but streets and buildings continue to release the warmth they collected during the day. For people living in crowded neighbourhoods, this means that relief from the heat arrives late or does not arrive at all.

The main cause is the material that cities are built from. Concrete, asphalt and brick absorb sunlight and store it far more effectively than soil or grass. Dark roads can reach surface temperatures above sixty degrees, and that heat is slowly given back to the surrounding air for hours. In addition, cities produce heat of their own through car engines, factories and air conditioners, which ironically push warm air outside in order to cool the rooms inside. Tall buildings also block the wind, so the warm air remains trapped between them. Narrow streets with few open spaces make the situation even worse, because there is little room for cool air from outside the city to move in. Satellite images taken at night clearly show these warm areas glowing like islands on a map, which is how the phenomenon received its name.

The consequences are not only uncomfortable but dangerous. During heatwaves, hospitals in dense urban areas record more cases of dehydration, heart problems and breathing difficulties, especially among elderly residents. Higher temperatures also increase the demand for electricity, which can overload power networks at exactly the moment when people need them most. Furthermore, warm air speeds up the chemical reactions that create ground-level ozone, so air quality often becomes worse on the hottest days.

Fortunately, planners have several tools to reduce the problem. Planting trees along streets provides shade and cools the air as leaves release water. Green roofs, which are covered with soil and plants, keep buildings cooler and absorb rainwater at the same time. Some cities have started painting roofs and pavements in light colours that reflect sunlight instead of absorbing it. None of these measures is expensive on its own, but together they can lower the temperature of a neighbourhood by two or three degrees, which may be enough to save lives during the next heatwave. Cities such as Paris, Singapore and Melbourne have already published long-term cooling strategies that combine these approaches. They measure temperatures street by street, identify the hottest neighbourhoods and direct money first to the places where vulnerable residents live, since the benefits are greatest there.

**baseline_15** (A2+):

On a hot summer evening, the middle of a big city can be much hotter than the land far away. Scientists name this difference the urban heat island. It is one of the most studied parts of modern towns. The effect is strong at night. Fields get cool fast but streets and buildings keep their heat. They hold the warmth they got during the day. For people in crowded places, this means help from the heat comes late or not at all.

The important reason is what cities are made of. Concrete, dark roads and brick take in sunlight. They hold it much better than grass or dirt. Dark streets can reach high temperatures above sixty degrees. That heat goes back to the air around for hours. Also, cities make their own heat. Cars, factories and air conditioners do this. These machines push warm air out to cool rooms inside. Tall buildings stop the wind too. So the warm air stays trapped between them. Narrow streets have few open spaces. This makes things worse. There is little room for cool air from outside to move in. Pictures taken at night show these warm areas clearly. They look like islands on a map. This is how the thing got its name.

The results are not just bad but also unsafe. In hot weather, hospitals in big cities see many cases of dry bodies, heart trouble and hard breathing, especially for old people. High temperatures also make people want more power. This can break the lines when folks want it most. Also, warm air makes fast changes that make bad air on hot days.

Luckily, planners have ways to fix this. Putting trees along roads gives shade and makes the air feel better as leaves give out water. Green roofs, which have dirt and plants on top, keep buildings cool and take in rain at the same time. Some towns paint tops and floors in light colors that bounce sun back instead of taking it in. None of these ideas costs much alone. But together they can make a place cooler by two or three degrees. This might save lives in the next hot spell. Towns like Paris, Singapore and Melbourne have made long plans to cool down. They check heat levels on every street. They find the hottest spots and send money first to places where weak people live, since help is best there.

**s1_check_15** (A2):

On a hot summer evening, the middle of a big city can be much hotter than the land far away. Scientists name this difference the urban heat island. It is one of the most studied parts of modern towns. The effect is strong at night. Fields in the country cool down fast. But streets and buildings keep giving out the heat they took in during the day. For people living in crowded areas, this means help from the heat comes late or does not come at all.

The important reason is the stuff cities are made of. Concrete, asphalt and brick take in sunlight and hold it much better than dirt or grass. Dark roads can get very hot. That heat is slowly given back to the air for many hours. Also, cities make their own heat from car engines, factories and air conditioners. These machines push warm air outside to cool the rooms inside. Tall buildings stop the wind. So the warm air stays trapped between them. Narrow streets with few open spaces make things worse. There is little room for cool air from outside the city to move in. Pictures taken at night show these warm areas glowing like islands on a map. This is how the thing got its name.

The results are not just bad but also very dangerous. When hot weather comes, hospitals in big cities see more sickness. People get dry and thirsty easily. Their hearts hurt badly too. Breathing gets hard for many old people living there. Hot sun makes us need more power with higher temperatures. This can break the electricity lines when we need them most. Warm air helps bad chemicals mix fast. These make bad air near the ground. So the sky looks dirty on hot days.

Good news is that leaders have tools to fix this. Putting trees on roads gives shade. Leaves let out water to cool the place nicely. Green roofs are covered with dirt and plants. They keep buildings cool while taking in rain at the same time. Some towns paint tops of houses light colors. This reflects sun instead of holding it. None of these ideas costs much alone. Together they drop the heat by two or three steps. This might save lives during the next hot spell. Places like Paris, Singapore and Melbourne have plans. They check heat in every street. They find the hottest spots first. Money goes to where weak people live. The help works best there for sure.

### STRESS-012

**Source** (B2):

Few objects in the universe capture the public imagination as strongly as black holes. They appear in films, novels and popular science programmes, often as mysterious tunnels to other worlds. The reality is in some ways even stranger than fiction. A black hole is a region of space where matter has been squeezed into such a small volume that nothing, not even light, can escape from it. For much of the twentieth century, many physicists doubted that such objects could really exist. Today, however, astronomers have collected overwhelming evidence that they are common throughout the universe.

The key to understanding black holes is gravity. Every object with mass pulls other objects towards it, and the more mass is concentrated in a small space, the stronger that pull becomes near its surface. To escape from Earth, a rocket must travel at about eleven kilometres per second. If the Earth were compressed to the size of a small coin while keeping the same mass, the speed needed to escape would exceed the speed of light. Because nothing can travel faster than light, nothing could escape at all. Most black holes form in a similar way, when very large stars run out of fuel and collapse under their own weight.

The boundary around a black hole is called the event horizon. It is not a solid surface but a point of no return: anything that crosses it can never come back out or send a signal to the outside world. Outside the event horizon, however, black holes can be surprisingly bright. Gas and dust that fall towards them are heated to millions of degrees as they spiral inwards, producing powerful X-rays. At the centre of most large galaxies, including our own Milky Way, there is a supermassive black hole with a mass of millions or even billions of suns.

For decades, astronomers could only study black holes indirectly, by observing their effects on nearby stars and gas. In 2019, an international team published the first image of the shadow of a black hole, located in a galaxy fifty-five million light years away. To achieve this, they combined data from radio telescopes across the world, effectively creating a single telescope as large as the Earth. A few years earlier, scientists had also detected gravitational waves, tiny ripples in space produced when two black holes collide. Together, these discoveries have opened a completely new window onto the most extreme objects in nature.

**baseline_15** (B1):

Few things in the world make people think about black holes. They show up in movies, books and popular science shows. These stories often talk about mysterious paths to other places. The real truth is strange even more than stories say. A black hole is an area of space where a lot of matter gets pushed into a very small book. Nothing can get out of it. Not even light can run away from this place. For most of the century from 1901 to 2000, many scientists did not believe such things could exist. Today, astronomers have found strong proof that they are common everywhere.

The main thing for knowing about black holes is gravity. Every thing with a lot pulls other things towards it. If you put a big deal of matter in a small space, the pull gets very strong near the surface. To get out from Earth, a ship must go at about eleven kilometres per second. If Earth became as small as a coin but kept the same lot, the speed needed to top would be faster than light. Because nothing can go faster than light, nothing could get out at all. Most black holes form in a similar way. Very large stars run out of fuel and fall down under their own weight.

The line around a black hole is called the event horizon. It is not a hard surface but a point of no return. Anything that crosses it can never come back out or send a sign to the outside world. Outside the event horizon, however, black holes can be surprisingly bright. Gas and dust that fall towards them are heated to millions of degrees as they spiral inwards. This makes powerful X-rays appear. At the centre of most large galaxies, including our own Milky Way, there is a very big black hole. It has a deal of weight equal to millions or even billions of suns.

For ten years, astronomers could only study black holes indirectly. They did this by watching their effects on nearby stars and gas. In 2019, a team published the first picture of the shadow of a black hole. This object was located in a galaxy fifty-five million light years away. To achieve this, they combined information from radio telescopes across the world. They made one big tool as large as the Earth. A few years earlier, scientists had also found tiny waves in space. These waves happen when two black holes crash together. Together, these discoveries have opened a new window onto the most extreme objects in nature.

**s1_check_15** (B1):

Few things in the world catch people interest as much as black holes. They show up in movies, books and simple science shows. Often they look like strange paths to other places. The real world is in some ways even weirder than stories. A black hole is an area where stuff gets pushed into a tiny space. Nothing can get out of it. Not even light can leave that place. For many years ago, many scientists did not think such things could exist. Today, however, astronomers have found strong proof they are common everywhere.

The main thing to know about black holes is gravity. Every thing with weight pulls other things towards it. The more weight is in a small spot, the stronger that pull gets near its skin. To get away from Earth, a ship must go at about eleven kilometers per second. If Earth became small like a coin but kept the same weight, the speed needed to leave would top the speed of light. Because nothing can go faster than light, nothing could get out at all. Most black holes form in a similar way. Very big stars run out of fuel and fall down under their own heavy weight.

The line around a black hole is called the event horizon. It is not a hard surface but a point of no return. Anything that crosses it can never come back out or send a sign to the outside world. Outside the event horizon, however, black holes can be surprisingly bright. Gas and dust that fall towards them are heated to millions of degrees as they spiral inwards. This makes powerful X-rays appear. At the centre of most large galaxies, including our own Milky Way, there is a very big black hole. It has a deal of weight equal to millions or even billions of suns.

For ten years, astronomers could only study black holes indirectly. They did this by watching their effects on nearby stars and gas. In 2019, an international team published the first picture of the shadow of a black hole. It was located in a galaxy fifty-five million light years away. To achieve this, they combined information from radio telescopes across the world. This made one big telescope as large as the Earth. A few years earlier, scientists had also found tiny waves in space. These waves were produced when two black holes hit each other. Together, these discoveries have opened a completely new window onto the most extreme objects in nature.

### STRESS-005

**Source** (B2):

Few people think about soil when they eat a meal, yet almost all of our food depends on a thin layer of earth at the surface of the land. This layer, called topsoil, contains most of the nutrients and living organisms that plants need to grow. It forms extremely slowly, often taking several hundred years to produce just a few centimetres. Because of this, soil is effectively a non-renewable resource on a human timescale, and losing it is a serious threat to future food production.

Soil erosion happens when wind or water removes topsoil faster than it can be replaced. Natural erosion has always existed, but modern farming has greatly increased its speed. When fields are ploughed and left bare between harvests, nothing holds the soil in place. Heavy rain washes it into rivers, while strong winds blow it away during dry periods. Steep slopes, overgrazing by animals and the removal of hedges and trees make the problem even worse. In some regions, farmers have lost half of their topsoil within a few generations. The problem is not limited to poor countries with limited technology. In the 1930s, the American Great Plains suffered a disaster known as the Dust Bowl, when years of intensive ploughing followed by severe drought allowed giant storms to carry millions of tonnes of soil across the continent, forcing many families to abandon their farms.

The effects are felt both on and off the farm. As fertile soil disappears, crops produce smaller harvests, and farmers must spend more money on chemical fertilisers to compensate. Meanwhile, the soil that is washed away does not simply vanish. It fills rivers and reservoirs with sediment, damages fish habitats and carries fertiliser into lakes, where it can cause harmful growths of algae.

Fortunately, farmers have many ways to protect their land. Crop rotation, in which different plants are grown on the same field in different years, keeps the soil healthier and less exposed. Cover crops, such as clover or rye, are planted after the main harvest so that roots hold the earth together during winter. Some farmers have stopped ploughing altogether and plant seeds directly into the remains of the previous crop. These methods require planning and sometimes new equipment, but they help to ensure that the soil will still be productive for the next generation. Governments can support these changes by rewarding farmers who protect their soil, for example through payments or tax reductions. Research programmes that measure soil health and share the results with farmers are also valuable, because many farmers are willing to change their methods once they can see clear evidence that the new approach works on their own land.

**baseline_15** (B1):

Few people think about soil when they eat a meal. Yet almost all of our food depends on a thin layer of earth at the surface of the land. This layer is called topsoil. It contains most of the nutrients and living organisms that plants need to grow. Plants need these things to become strong and healthy. The topsoil forms extremely slowly over time. Often it takes several hundred years to produce just a few centimetres of new soil. Because of this slow growth, soil is effectively a non-renewable resource on a human timescale. Losing it is a serious threat to future food production for everyone. Soil erosion happens when wind or water removes topsoil faster than it can be replaced by nature.

Natural erosion has always existed in the world before humans arrived. Modern farming has greatly increased its speed and damage. When fields are ploughed and left bare between harvests, nothing holds the soil in place against strong forces. Heavy rain washes the loose dirt into rivers quickly. Strong winds blow it away during dry periods when there is no cover. Steep slopes make the problem even worse for farmers everywhere. Overgrazing by animals also damages the ground surface badly. The removal of hedges and trees makes the situation much worse too. In some regions, farmers have lost half of their topsoil within a few generations of hard work. The problem is not limited to poor countries with limited technology or money. In the 1930s, the American Great Plains suffered a disaster known as the Dust Bowl. Years of intensive ploughing followed by severe drought allowed giant storms to carry millions of tonnes of soil across the continent. These storms destroyed many farms and fields. The wind took away everything that farmers had planted for years. This forced many families to abandon their farms and leave their homes behind.

The bad results happen on the farm and outside it too. When good earth disappears, plants make small harvests. Farmers must pay more for chemicals to fix the land. At the same time, dirt that falls into rivers does not go away. It fills water places with sand. This hurts fish homes. It also takes food stuff into lakes.

There, bad green growth can start. Good news is farmers have many ways to help their land. Crop rotation, growing different plants on the same land each year, keeps earth healthy and safe. Growing Cover crops after the main harvest helps roots hold dirt together in winter. Some farmers do not turn the ground at all. They put seeds in what was left of the last plant. These ways need thought and new tools sometimes. But they help make sure the land works for children later. Leaders can help these changes by giving money to those who fix their earth. For example, they give cash or lower taxes. Study groups check how well the ground is doing. They share results with farmers. Many farmers are glad to change ways when they see proof. They want to try new things on their own land if it works well.

**s1_check_15** (B1):

Few people think about soil when they eat a meal. Yet almost all food depends on a thin layer of earth at the surface. This layer is called topsoil. It holds most nutrients and life that plants need to grow. It forms very slowly. Often it takes several hundred years to make just a few centimetres. Because of this, soil is like a non-renewable resource for humans. Losing it is a big threat to future food production.

Soil erosion happens when wind or water removes topsoil faster than it can be replaced. Natural erosion has always existed. But modern farming greatly increased its speed. When fields are dug and left bare between harvests, nothing holds the soil in place. Heavy rain washes it into rivers. Strong winds blow it away during dry times. Steep slopes make the problem even worse. Animals eating too much grass also hurts the land. Removing bushes and trees makes things bad too. In some places, farmers lost half their topsoil within a few generations. The problem is not just in poor countries with little technology. In the 1930s, the American Great Plains suffered a disaster known as the Dust Bowl. Years of digging followed by severe dry weather allowed giant storms to carry millions of t of soil across the continent. This forced many families to leave their farms.

The problems happen on farms and also nearby. When good earth disappears, plants give smaller harvests. Farmers must spend more cash to fix the land. They buy special chemicals to help crops grow well. At the same time, dirt that falls into rivers does not just disappear. It fills water places with sand and mud. This hurts fish homes and carries food for bad green growth in lakes. The green stuff can hurt animals and people too.

Good news is that farmers have many ways to save their land. Crop rotation means growing different plants on the same field each year. This keeps the earth healthy and safe from wind or rain. Cover crops, like clover or rye, are planted after the main harvest. Their roots hold the ground together during cold winter months. Some farmers stop ploughing altogether now. They plant seeds directly into old plant remains instead. These methods need planning and sometimes new tools. But they help ensure the land stays useful for future families. Governments can support these changes by paying farmers who protect their earth. They might give money or lower taxes as a reward. Research groups that check earth health and share results are very valuable. Many farmers are glad to change their ways once they see clear proof. They want to try new approaches on their own land if it works well.

