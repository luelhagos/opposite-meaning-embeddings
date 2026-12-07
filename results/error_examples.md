# Examples for the error analysis

Base model: `intfloat/multilingual-e5-base`. 758 test questions, 123 of them wrong in the baseline. Fine-tuned models: `arabic`, `both`, `negation`, `tigrinya`, `control_arabic`, `control`, `control_tigrinya`.

## Still wrong

Wrong in the baseline and in every fine-tuned model. 29 questions on 24 sentences.

| Sentence | Candidates | Query language | Edit type | Change | English |
| --- | --- | --- | --- | --- | --- |
| devtest-0014 | Tigrinya | Arabic | antonym | ንቕድሚት → ንድሕሪት | We agree with the USOC's statement that the interests of our athletes and clubs, and their sport, may be better served by moving forward with meaningful change within our organization, rather than decertification. |
| devtest-0033 | Tigrinya | Arabic | number | ዒስራ → ሓምሳ | A car bomb detonated at police headquarters in Gaziantep, Turkey yesterday morning killed two police officers and injured more than twenty other people. |
| devtest-0143 | Tigrinya | English | antonym | መሕዘኒ → መሐጐሲ | Although Winfrey was tearful in her farewell, she made it clear to her fans she will be back. |
| devtest-0266 | Tigrinya | Arabic | antonym | ንግሆ → ምሸት | The Director of Public Prosecutions, Kier Starmer QC, gave a statement this morning announcing the prosecution of both Huhne and Pryce. |
| devtest-0394 | Tigrinya | Arabic, English | antonym | ምዉቕ → ዝሑል | In the warm climate of the Middle East, the house was not so important. |
| devtest-0488 | Tigrinya | Arabic, English | antonym | መስፍናዊ → ዘመናዊ | In the manner that Paris is known as the fashion capital of the contemporary world, Constantinople was regarded as the fashion capital of feudal Europe. |
| devtest-0498 | Tigrinya | Arabic | antonym | መነባብሮኣዊ → ንግዳዊ | Historically most farmers were engaged in subsistence agriculture and this is still the case in many developing nations. |
| devtest-0516 | Tigrinya | English | negation | ኣድላይ → ዘይኣድላይ | Foster care is supposed to provide all the necessities that were lacking in the home they were previously taken from. |
| devtest-0533 | Tigrinya | Arabic, English | number | ደቃይቅ → ሰዓታት | Sleep interruption is the process of purposefully awakening during your normal sleep period and falling asleep a short time later (10–60 minutes). |
| devtest-0695 | Tigrinya | English | antonym | ሒደት → ብዙሕ | Large areas further north are quite sparsely populated and some is nearly uninhabited wilderness. |
| devtest-0722 | Tigrinya | Arabic, English | antonym | ምብራቕ → ምዕራብ | The Kruger National Park (KNP) lies in the north-east of South Africa and runs along the border of Mozambique in the east, Zimbabwe in the north, and the southern border is the Crocodile River. |
| devtest-0802 | Tigrinya | Arabic, English | antonym | ጎቦ → ሜዳ | Anyone who's going to drive at high latitudes or over mountain passes should consider the possibility of snow, ice, or freezing temperatures. |
| devtest-0845 | Tigrinya | English | antonym | ኩሎም → ሒደት | First, most riders wear riding boots with a heel and a smooth, quite narrow, sole. |
| devtest-0001 | Arabic | Tigrinya | antonym | الأولى. → الأخيرة. | Dr. Ehud Ur, professor of medicine at Dalhousie University in Halifax, Nova Scotia and chair of the clinical and scientific division of the Canadian Diabetes Association cautioned that the research is still in its early days. |
| devtest-0039 | Arabic | Tigrinya | negation | واجه → لم يواجه | During his trip, Iwasaki ran into trouble on many occasions. |
| devtest-0084 | Arabic | English | number | قدم. → متر. | Water is spilling over the levee in a section 100 feet wide. |
| devtest-0143 | Arabic | Tigrinya | antonym | متأثرةً → مبتهجةً | Although Winfrey was tearful in her farewell, she made it clear to her fans she will be back. |
| devtest-0193 | Arabic | Tigrinya | negation | سيظل → لن يظل | Perry stated that he would "return to Texas to assess the results of tonight's caucus, determine whether there is a path forward for myself in this race", but later said that he would remain in the race and compete in the January 21 South Carolina primary. |
| devtest-0241 | Arabic | Tigrinya | antonym | قصيرة → طويلة | Michael Schumacher ended his race not long after Alonso, because of the suspension damage in the numerous battles during the race. |
| devtest-0444 | Arabic | English | antonym | المحايدة. → المعادية. | Britain mined international waters to prevent any ships from entering entire sections of ocean, causing danger to even neutral ships. |
| devtest-0455 | Arabic | Tigrinya | antonym | مفتوحةً → مغلقةً | Also after the Revolution occupations were open to all male applicants allowing the most ambitious and successful to succeed. |
| devtest-0498 | Arabic | English | antonym | النامية. → المتقدمة. | Historically most farmers were engaged in subsistence agriculture and this is still the case in many developing nations. |
| devtest-0695 | Arabic | Tigrinya | antonym | قليلة → كثيفة | Large areas further north are quite sparsely populated and some is nearly uninhabited wilderness. |
| devtest-0991 | Arabic | Tigrinya | antonym | شمال → جنوب | But being placed in the "high tropics" just a few degrees north of equator you will need to deal with both heat (always) and strong sun (when the sky is clear, more rarely). |

## Fixed

Wrong in the baseline, right in every model trained with flips. 22 questions on 19 sentences.

| Sentence | Candidates | Query language | Edit type | Change | English |
| --- | --- | --- | --- | --- | --- |
| devtest-0298 | Tigrinya | English | number | ሓምሻይ → ሳልሳይ | It is Martelly's fifth CEP in four years. |
| devtest-0341 | Tigrinya | Arabic, English | antonym | ደቀቕቲ → ዓበይቲ | Gold may be worked into all sorts of shapes. It can be rolled into tiny shapes. |
| devtest-0523 | Tigrinya | Arabic, English | antonym | ብልክዕ → ብጌጋ | Oliver Sacks, in his paper The President's Speech, indicated how people who are unable to understand speech because of brain damage are nevertheless able to assess sincerity accurately. |
| devtest-0560 | Tigrinya | Arabic, English | antonym | ዝያዳ → ዝወሓደ | This became common practice, but the iron caused more wear on the wooden wheels of the wagons. |
| devtest-0640 | Tigrinya | Arabic | negation | ዘጠቃልሉ → ዘየጠቃልሉ | You can also have alloys that include small amounts of non-metallic elements like carbon. |
| devtest-0684 | Tigrinya | English | antonym | ኮፍ → ደው | Technology offers the solution with virtual field trips. Students can look at museum artifacts, visit an aquarium, or admire beautiful art while sitting with their class. |
| devtest-0714 | Tigrinya | Arabic | negation | እንተኾነት፣ → እንተዘይኾነት፣ | While Goma is reasonably safe, any visits outside of Goma should be researched to understand the state of the fighting that persists in the North Kivu province. |
| devtest-0831 | Tigrinya | Arabic | negation | እዩ፣ → ኣይኮነን፣ | Curiously, though, mobile phone service is much stronger here than along many other stretches of the route, e.g. the Pennsylvania Wilds. |
| devtest-0860 | Tigrinya | English | antonym | ይቑጥቡ → የባኽኑ | Similarly, by having a Schengen visa, you do not need to apply for visas to each of the Schengen member countries separately, hence saving time, money and paperwork. |
| devtest-0991 | Tigrinya | English | antonym | ሰሜን → ደቡብ | But being placed in the "high tropics" just a few degrees north of equator you will need to deal with both heat (always) and strong sun (when the sky is clear, more rarely). |
| devtest-0249 | Arabic | Tigrinya | negation | (nothing) → غير | NHK also reported that the Kashiwazaki Kariwa nuclear power plant in Niigata prefecture was operating normally. |
| devtest-0338 | Arabic | English | antonym | مغلقة، → مفتوحة، | Fears of lack of transportation raised the possibility that the game would be forced to play behind closed doors without the team's supporters. |
| devtest-0365 | Arabic | Tigrinya | negation | (nothing) → لا | Lion prides act much like packs of wolves or dogs, animals surprisingly similar to lions (but not other big cats) in behavior, and also very deadly to their prey. |
| devtest-0504 | Arabic | Tigrinya | negation | كان → لم يكن | Such children are called "feral" or wild. Some feral children have been confined by people (usually their own parents); in some cases this child abandonment was due to the parents' rejection of a child's severe intellectual or physical impairment. |
| devtest-0818 | Arabic | Tigrinya | negation | عدم → (nothing) | If an iron isn't available, or if you don't fancy wearing ironed socks, then you can try using a hairdryer, if available. |
| devtest-0822 | Arabic | English | antonym | حسنة → سيئة | Filters vary in effectiveness, and should you have a concern, then you should consider buying your water in a sealed bottle from a reputable company. |
| devtest-0841 | Arabic | English | antonym | واسعٍ → ضيقٍ | Now widely available throughout the archipelago, Javanese cuisine features an array of simply seasoned dishes, the predominant flavorings the Javanese favor being peanuts, chillies, sugar (especially Javanese coconut sugar) and various aromatic spices. |
| devtest-0844 | Arabic | Tigrinya | negation | (nothing) → لا | If a rider is thrown from a horse but has a foot caught in the stirrup, they could be dragged if the horse runs away. To minimize this risk, a number of safety precautions can be taken. |
| devtest-0920 | Arabic | Tigrinya | negation | هي → ليست | Boating is a national pastime in Finland, with a boat to every seven or eight people. |

## Right with `arabic`, wrong with `control_arabic`

Right in every seed of the run trained with flips, wrong in every seed of the control. 30 questions on 24 sentences.

| Sentence | Candidates | Query language | Edit type | Change | English |
| --- | --- | --- | --- | --- | --- |
| devtest-0014 | Tigrinya | English | antonym | ንቕድሚት → ንድሕሪት | We agree with the USOC's statement that the interests of our athletes and clubs, and their sport, may be better served by moving forward with meaningful change within our organization, rather than decertification. |
| devtest-0033 | Tigrinya | English | number | ዒስራ → ሓምሳ | A car bomb detonated at police headquarters in Gaziantep, Turkey yesterday morning killed two police officers and injured more than twenty other people. |
| devtest-0039 | Tigrinya | Arabic, English | negation | አትዩ። → ኣይኣተወን። | During his trip, Iwasaki ran into trouble on many occasions. |
| devtest-0119 | Tigrinya | English | antonym | ሒደት → ብዙሓት | His work is of such recognized quality and detail that he is one of the very few "household names" among philatelists. Some specialize in collecting his work alone. |
| devtest-0227 | Tigrinya | Arabic, English | number | ፋልማይ → ካልኣይ | Murray lost the first set in a tie break after both men held each and every serve in the set. |
| devtest-0298 | Tigrinya | Arabic, English | number | ሓምሻይ → ሳልሳይ | It is Martelly's fifth CEP in four years. |
| devtest-0327 | Tigrinya | English | antonym | ክወስድ → ክገድፍ | He has been unable to take the drugs needed to overcome his pain as they are banned from the Games. |
| devtest-0444 | Tigrinya | Arabic | negation | ዓደነት፣ → ኣይዓደነትን፣ | Britain mined international waters to prevent any ships from entering entire sections of ocean, causing danger to even neutral ships. |
| devtest-0497 | Tigrinya | English | antonym | ንምዕባይ → ንምንካይ | Subsistence agriculture is a simple, often organic, system using saved seed native to the ecoregion combined with crop rotation or other relatively simple techniques to maximize yield. |
| devtest-0498 | Tigrinya | English | antonym | መነባብሮኣዊ → ንግዳዊ | Historically most farmers were engaged in subsistence agriculture and this is still the case in many developing nations. |
| devtest-0523 | Tigrinya | Arabic, English | antonym | ብልክዕ → ብጌጋ | Oliver Sacks, in his paper The President's Speech, indicated how people who are unable to understand speech because of brain damage are nevertheless able to assess sincerity accurately. |
| devtest-0597 | Tigrinya | Arabic, English | antonym | ንቡዝሓት → ንውሑዳት | Periodic rhythms, which are not simply responses to external periodic cues, have been documented for most living beings, including bacteria, fungi, plants, and animals. |
| devtest-0626 | Tigrinya | Arabic | number | ሹድሽተ → ዓሰርተ | The Amazon is also the widest river on Earth, at times six miles wide. |
| devtest-0714 | Tigrinya | Arabic, English | negation | እንተኾነት፣ → እንተዘይኾነት፣ | While Goma is reasonably safe, any visits outside of Goma should be researched to understand the state of the fighting that persists in the North Kivu province. |
| devtest-0849 | Tigrinya | English | antonym | ቁልቁለት → ዓቐበት | Downhill snowsports, which include skiing and snowboarding, are popular sports involving sliding down snow-covered terrain with skis or a snowboard attached to your feet. |
| devtest-0860 | Tigrinya | English | antonym | ይቑጥቡ → የባኽኑ | Similarly, by having a Schengen visa, you do not need to apply for visas to each of the Schengen member countries separately, hence saving time, money and paperwork. |
| devtest-0101 | Arabic | Tigrinya | number | 6000 → 60000 | However, the percentage of XDR-TB in the entire group of people with tuberculosis still seems to be low; 6,000 of the total 330,000 people infected at any particular moment in South Africa. |
| devtest-0188 | Arabic | English | antonym | "تافهة" → "جدية" | Chambers, an agnostic, argues that his lawsuit is "frivolous" and "anybody can sue anybody." |
| devtest-0249 | Arabic | Tigrinya | negation | (nothing) → غير | NHK also reported that the Kashiwazaki Kariwa nuclear power plant in Niigata prefecture was operating normally. |
| devtest-0597 | Arabic | Tigrinya | antonym | لمعظم → لأقلّيّة | Periodic rhythms, which are not simply responses to external periodic cues, have been documented for most living beings, including bacteria, fungi, plants, and animals. |
| devtest-0676 | Arabic | Tigrinya | antonym | ظهور → اختفاء | The rise of new technologies allows us to see and investigate brain structures and processes never seen before. |
| devtest-0700 | Arabic | Tigrinya | antonym | واسع → ضيق | The Arabs also brought Islam to the lands, and it took in a big way in the Comoros and Mayotte. |
| devtest-0722 | Arabic | English | antonym | شرقاً، → غرباً، | The Kruger National Park (KNP) lies in the north-east of South Africa and runs along the border of Mozambique in the east, Zimbabwe in the north, and the southern border is the Crocodile River. |
| devtest-0844 | Arabic | Tigrinya | negation | (nothing) → لا | If a rider is thrown from a horse but has a foot caught in the stirrup, they could be dragged if the horse runs away. To minimize this risk, a number of safety precautions can be taken. |

## Right with `both`, wrong with `control`

Right in every seed of the run trained with flips, wrong in every seed of the control. 14 questions on 11 sentences.

| Sentence | Candidates | Query language | Edit type | Change | English |
| --- | --- | --- | --- | --- | --- |
| devtest-0084 | Tigrinya | Arabic, English | number | ፊት → ሜተር | Water is spilling over the levee in a section 100 feet wide. |
| devtest-0119 | Tigrinya | Arabic, English | antonym | ሒደት → ብዙሓት | His work is of such recognized quality and detail that he is one of the very few "household names" among philatelists. Some specialize in collecting his work alone. |
| devtest-0194 | Tigrinya | English | negation | ክትዛዝሞ → ከይትዛዝሞ | Bachmann, who won the Ames Straw Poll in August, decided to end her campaign. |
| devtest-0227 | Tigrinya | Arabic, English | number | ፋልማይ → ካልኣይ | Murray lost the first set in a tie break after both men held each and every serve in the set. |
| devtest-0298 | Tigrinya | Arabic | number | ሓምሻይ → ሳልሳይ | It is Martelly's fifth CEP in four years. |
| devtest-0444 | Tigrinya | Arabic | negation | ዓደነት፣ → ኣይዓደነትን፣ | Britain mined international waters to prevent any ships from entering entire sections of ocean, causing danger to even neutral ships. |
| devtest-0824 | Tigrinya | Arabic | antonym | ብዝኸፍአ → ብዝሓሸ | Pests can spoil food, cause irritation, or in a worse case cause allergic reactions, spread venom, or transmit infections. |
| devtest-0988 | Tigrinya | English | antonym | ብሉጽ → ሕማቕ | Plants look their best when in a natural environment, so resist the temptation to remove even "just one" specimen. |
| devtest-0597 | Arabic | Tigrinya | antonym | لمعظم → لأقلّيّة | Periodic rhythms, which are not simply responses to external periodic cues, have been documented for most living beings, including bacteria, fungi, plants, and animals. |
| devtest-0676 | Arabic | Tigrinya | antonym | ظهور → اختفاء | The rise of new technologies allows us to see and investigate brain structures and processes never seen before. |
| devtest-0841 | Arabic | English | antonym | واسعٍ → ضيقٍ | Now widely available throughout the archipelago, Javanese cuisine features an array of simply seasoned dishes, the predominant flavorings the Javanese favor being peanuts, chillies, sugar (especially Javanese coconut sugar) and various aromatic spices. |

## Right with `negation`, wrong with `control`

Right in every seed of the run trained with flips, wrong in every seed of the control. 10 questions on 9 sentences.

| Sentence | Candidates | Query language | Edit type | Change | English |
| --- | --- | --- | --- | --- | --- |
| devtest-0194 | Tigrinya | Arabic, English | negation | ክትዛዝሞ → ከይትዛዝሞ | Bachmann, who won the Ames Straw Poll in August, decided to end her campaign. |
| devtest-0298 | Tigrinya | Arabic | number | ሓምሻይ → ሳልሳይ | It is Martelly's fifth CEP in four years. |
| devtest-0444 | Tigrinya | Arabic | negation | ዓደነት፣ → ኣይዓደነትን፣ | Britain mined international waters to prevent any ships from entering entire sections of ocean, causing danger to even neutral ships. |
| devtest-0498 | Tigrinya | English | antonym | መነባብሮኣዊ → ንግዳዊ | Historically most farmers were engaged in subsistence agriculture and this is still the case in many developing nations. |
| devtest-0188 | Arabic | English | antonym | "تافهة" → "جدية" | Chambers, an agnostic, argues that his lawsuit is "frivolous" and "anybody can sue anybody." |
| devtest-0317 | Arabic | Tigrinya | antonym | سيسرع → سيبطئ | His research showed that if a hormone was administered it would speed up the baby's foetal lung maturation. |
| devtest-0497 | Arabic | Tigrinya | antonym | لزيادة → لتقليل | Subsistence agriculture is a simple, often organic, system using saved seed native to the ecoregion combined with crop rotation or other relatively simple techniques to maximize yield. |
| devtest-0841 | Arabic | English | antonym | واسعٍ → ضيقٍ | Now widely available throughout the archipelago, Javanese cuisine features an array of simply seasoned dishes, the predominant flavorings the Javanese favor being peanuts, chillies, sugar (especially Javanese coconut sugar) and various aromatic spices. |
| devtest-0886 | Arabic | Tigrinya | antonym | أكثر → أقل | Searches at security checkpoints have also become far more intrusive in the post-September 11, 2001 era. |

## Right with `tigrinya`, wrong with `control_tigrinya`

Right in every seed of the run trained with flips, wrong in every seed of the control. 10 questions on 9 sentences.

| Sentence | Candidates | Query language | Edit type | Change | English |
| --- | --- | --- | --- | --- | --- |
| devtest-0119 | Tigrinya | English | antonym | ሒደት → ብዙሓት | His work is of such recognized quality and detail that he is one of the very few "household names" among philatelists. Some specialize in collecting his work alone. |
| devtest-0194 | Tigrinya | English | negation | ክትዛዝሞ → ከይትዛዝሞ | Bachmann, who won the Ames Straw Poll in August, decided to end her campaign. |
| devtest-0227 | Tigrinya | Arabic, English | number | ፋልማይ → ካልኣይ | Murray lost the first set in a tie break after both men held each and every serve in the set. |
| devtest-0444 | Tigrinya | Arabic | negation | ዓደነት፣ → ኣይዓደነትን፣ | Britain mined international waters to prevent any ships from entering entire sections of ocean, causing danger to even neutral ships. |
| devtest-0523 | Tigrinya | English | antonym | ብልክዕ → ብጌጋ | Oliver Sacks, in his paper The President's Speech, indicated how people who are unable to understand speech because of brain damage are nevertheless able to assess sincerity accurately. |
| devtest-0714 | Tigrinya | Arabic | negation | እንተኾነት፣ → እንተዘይኾነት፣ | While Goma is reasonably safe, any visits outside of Goma should be researched to understand the state of the fighting that persists in the North Kivu province. |
| devtest-0338 | Arabic | English | antonym | مغلقة، → مفتوحة، | Fears of lack of transportation raised the possibility that the game would be forced to play behind closed doors without the team's supporters. |
| devtest-0340 | Arabic | English | number | جيلين → جيلاً | Researchers from Princeton University in the United States and Uppsala University in Sweden reported the new species evolved in just two generations, though this process had been believed to take much longer, due to breeding between an endemic Darwin finch, Geospiza fortes, and the immigrant cactus finch, Geospiza conirostris. |
| devtest-0841 | Arabic | English | antonym | واسعٍ → ضيقٍ | Now widely available throughout the archipelago, Javanese cuisine features an array of simply seasoned dishes, the predominant flavorings the Javanese favor being peanuts, chillies, sugar (especially Javanese coconut sugar) and various aromatic spices. |
