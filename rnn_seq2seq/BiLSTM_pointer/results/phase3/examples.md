# Phase 3 test examples (seed 42)

571 test headlines where the pointer copied a name or rare word from the article that the original missed and word F1 went up; 173 where pointer word F1 is lower than the original's.

## Pointer copied a name / rare word the original got wrong

**id 9406**  copied: Fateh, Ali, Sonu, Aazaadiyan, Begum, Jaan
- reference: Rahat Fateh Ali, Sonu Nigam sing 'Aazaadiyan' for Begum Jaan
- original:  Salman , Farhan , Kabir feature song for ' Padmavati '  (F1 0.118)
- pointer:   Sonu , Ali Fateh the song Aazaadiyan ' Begum Jaan '  (F1 0.667)
- + coverage: Sonu , Ali Fateh sung song Aazaadiyan ' Begum Jaan '  (F1 0.667)

**id 9143**  copied: Hyderabad, drain, thick, toxic, foam
- reference: Hyderabad drain spills thick toxic foam onto streets
- original:  Pune 's tallest church blames fire on fire  (F1 0.0)
- pointer:   Man drain thick to make toxic foam streets in Hyderabad  (F1 0.667)
- + coverage: Hyderabad 's drain foam A thick onto the streets  (F1 0.706)

**id 9250**  copied: diversions, Pakistan, timing, Operation, Sindoor
- reference: What diversions did India use to blindside Pakistan about timing of Operation Sindoor?
- original:  India to have ' Space ' in India  (F1 0.211)
- pointer:   There to ' diversions ' to Operation Pakistan about timing Sindoor  (F1 0.636)
- + coverage: There three ' diversions ' to about Pakistan about timing Sindoor  (F1 0.545)

**id 9531**  copied: Tamma, Again, Badrinath, Ki, Dulhania
- reference: 'Tamma Tamma Again' song from Badrinath Ki Dulhania released
- original:  ' Single Rehne ' song from ' Rustom ' released  (F1 0.4)
- pointer:   ' Tamma ... Again ' song from ' Badrinath Ki Dulhania ' out  (F1 0.824)
- + coverage: ' last Tamma Again ' song from ' Badrinath Ki Dulhania ' out  (F1 0.778)

**id 9138**  copied: Mika, Singh, Daler, Mehndi
- reference: Mika Singh shares pic with brother Daler Mehndi on his b'day
- original:  This is my b 'day , tweets user on his 82nd birthday  (F1 0.348)
- pointer:   Mika Singh shares pic with brother 's Mehndi Daler on his b 'day  (F1 0.96)
- + coverage: Mika Singh shares brother with his Daler birthday  (F1 0.7)

**id 9833**  copied: Malala, Yousafzai, Messenger, Peace
- reference: Malala Yousafzai chosen as UN Messenger of Peace
- original:  UN invites UN chief 's largest solo award  (F1 0.125)
- pointer:   UN invites Malala Yousafzai Messenger Peace  (F1 0.714)
- + coverage: UN selected Malala Yousafzai as Peace honour  (F1 0.667)

**id 9182**  copied: Steve, Jobs, Hall, Fame
- reference: Steve Jobs enters Int'l Photography Hall of Fame
- original:  Apple Co-founder wins its National Music Awards  (F1 0.0)
- pointer:   Steve Jobs beats International Hall of Fame museum  (F1 0.588)
- + coverage: Steve Jobs enters Fame Hall of Fame  (F1 0.75)

**id 9662**  copied: Warne, rockstar, meant, Jadeja
- reference: Warne called me rockstar, didn't know what it meant: Jadeja
- original:  I don 't think I was a lot in my career : Kohli  (F1 0.087)
- pointer:   I don 't know what rockstar meant to Warne : Jadeja  (F1 0.667)
- + coverage: I don 't know what ' meant cricket ' : Shane Jadeja  (F1 0.5)

**id 9904**  copied: Derek, O, 'Brien, filter
- reference: Shashi Tharoor, Derek O'Brien take 'dog filter challenge'
- original:  TMC MP calls photo with ' butt-scratching ' out  (F1 0.0)
- pointer:   Derek O 'Brien shares pictures with Snapchat dog filter  (F1 0.556)
- + coverage: Congress tweets 'Brien 's pictures on Snapchat dog filter  (F1 0.333)

**id 9620**  copied: First, Lady, Forbes, Powerful
- reference: US First Lady not on Forbes Powerful Women list for 1st time
- original:  How is the significance of the world 2017 ?  (F1 0.0)
- pointer:   Forbes not world 's Lady First Lady Powerful  (F1 0.5)
- + coverage: Forbes not world 's Lady First Powerful of 100 Most Women  (F1 0.522)

## Pointer did worse

**id 9384**
- reference: Sensex, Nifty end flat in week ended March 11
- original:  Sensex , Nifty end flat in week  (F1 0.8)
- pointer:   Sensex gains Nifty points in 71 years  (F1 0.375)
- + coverage: Sensex gains Nifty points in Nifty  (F1 0.4)
- article: The benchmark Sensex and broader Nifty ended flat in the week ended March 11, gaining 71.51 and 24.85 points to close at 24,717.99 and 7,510.20 respectively. Analysts attributed the gains to sustained capital inflows by foreign investors and hopes of a rate cut by the RBI, after the fiscal deficit t...

**id 9153**
- reference: In Pictures: The colours of winter captured using drones
- original:  In Pictures : Expressions of the world  (F1 0.533)
- pointer:   Video explains how reveals world 's winter  (F1 0.125)
- + coverage: Video explains how world 's collection  (F1 0.0)
- article: SkyPixel, a drone photography website has compiled a collection of photographs of the winter season around the world captured using drones. The collection includes photographs of the frozen Baikal lake in Siberia, fishing in the Chinese city of Wuhu, snow-covered pine trees in North America and a sn...

**id 9476**
- reference: First President of the USA elected on this day
- original:  US President elected President of United President  (F1 0.375)
- pointer:   George Washington unanimously as America 's America  (F1 0.0)
- + coverage: George Washington unanimously elected in America  (F1 0.133)
- article: George Washington was unanimously elected as the first President of the United States of America on February 4, 1789. Prior to that, he was the leader of the Continental Army and the chairman of the Continental Congress. John Adams of Massachusetts, who received 34 votes, was elected as the Vice Pre...

**id 9520**
- reference: Ranveer Singh dances to Govinda's song
- original:  Video shows Ranveer Singh 's ' song ' released  (F1 0.571)
- pointer:   Video shows Ranveer 's ' dancing Aur Bole ' online  (F1 0.267)
- + coverage: Video shows Ranveer dancing the song from ' Shola Aur Bole '  (F1 0.235)
- article: A video of actor Ranveer Singh dancing to the song 'Bole Bole Dil Mera Bole' from the 1992 film 'Shola Aur Shabnam' starring Govinda has been shared online. "Chi Chi I love you," Ranveer said in the video. He also revealed that his caller tune is a song from Govinda's 1994 film 'Raja Babu'. Govinda ...

**id 9759**
- reference: Indian-origin boy dies after 'cheese prank' at London school
- original:  Indian-origin boy dies after trying to hit a boy  (F1 0.5)
- pointer:   Man boy carries due to dairy products in prank  (F1 0.211)
- + coverage: Indian-origin boy dies after dairy forced to him  (F1 0.526)
- article: An Indian-origin boy Karanbir Cheema with an allergy to dairy products died due to a reaction after a piece of cheese was allegedly forced on him as a prank in his school. The 13-year-old died on Sunday after battling for ten days in a children's hospital. The police also arrested Karanbir's classma...
