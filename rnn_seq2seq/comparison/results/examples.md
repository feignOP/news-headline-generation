# Examples: 6 test articles (ids drawn once, seed 0)

Headlines: test, best_bertscore, D2 (and D2u where it differs).

## id 9298

**Article:** Police in England ' jokingly ' conducted a breath test on a toddler who drove up to them in her pink plastic car when they were trying to seize an uninsured vehicle . The police posted a picture of the incident and said , " Officers asked the driver 's parents if she had been drinking . They replied she 'd had a couple of bottles that morning " .

**Reference:** England police ' jokingly ' conduct breath test on toddler

| ID | Model | D2 | D2u |
|---|---|---|---|
| A1 | RNN 512 | Man arrested for trying to kill woman 's mother |  |
| A2 | GRU 512 | ' Police to test a road ' on phone in London |  |
| A3 | LSTM 512 | ' Police ' policy driver calls to work |  |
| A4 | BiLSTM 256x2 | ' Police arrested ' |  |
| A5 | RNN 512 + pointer | ' jokingly conducted ' to be pink test |  |
| A6 | GRU 512 + pointer | ' Police test ' to up in pink plastic car |  |
| A7 | LSTM 512 + pointer | England finds ' test ' conducted test on toddler plastic |  |
| A8 | BiLSTM 256x2 + pointer | ' conducted ' test to breath in a plastic test |  |
| G0 | GRU 256 pointer x8.31 (as built) | ' jokingly ' breath over breath test on them to pink plastic |  |
| G1 | GRU 256 pointer x13 | England police calls ' test ' breath test on <UNK> plastic | England police calls ' test ' breath test on toddler plastic |
| G2 | GRU 256 no pointer x13 | ' Police ' removed to pets with Christmas car |  |
| G3 | GRU 512 pointer x13 | ' jokingly ' trending on <UNK> 's <UNK> test | ' jokingly ' trending on toddler 's toddler test |
| G4 | GRU 512 no pointer x13 | ' Police ' makers shot on fire during car damaged |  |
| R0 | M4 scaled dot x1 (as built) | ' J & K facing huge to be a ball-boy : YOTN2 |  |
| R1 | M4 scaled dot x13 | Video : Rabies infected on train to save pregnant |  |
| R2 | M4 Bahdanau x1 | ' The Silence ' contestants on Twitter today |  |
| R3 | M4 Bahdanau x13 | ' Atheist ' inventor to train accident in Mumbai |  |
| I1 | Ihina RNN 512 (her recipe) | UK police uses ' elephent ' forcibly dragged up to Kashmiri |  |
| I2 | Ihina RNN 512 + pointer (her recipe) | ' conducted ' breath test on toddler vehicle |  |

## id 9553

**Article:** Sunrisers Hyderabad bowling coach Muttiah Muralitharan has said current Sri Lankan cricketers are " not capable enough " to play in the IPL . " Australia , New Zealand , South Africa and England , there are a lot of good players there . The tournament can have 32 international players , our guys don 't fit into it ... We had great players but they all retired , " said Muralitharan .

**Reference:** Sri Lankan players not capable enough to play in IPL : Murali

| ID | Model | D2 | D2u |
|---|---|---|---|
| A1 | RNN 512 | Virat Kohli to get up as captain , says Kohli |  |
| A2 | GRU 512 | Chennai players play to play game in Australia : Australia |  |
| A3 | LSTM 512 | Sri Lankan cricket team not a mistake : Sehwag |  |
| A4 | BiLSTM 256x2 | SL are doping , play don 't play in IPL : Ganguly |  |
| A5 | RNN 512 + pointer | Sri are not capable enough capable IPL play : Muttiah |  |
| A6 | GRU 512 + pointer | Muttiah Lankan enough to play in IPL : Muttiah |  |
| A7 | LSTM 512 + pointer | Sri are cricketers capable to play in IPL : Muralitharan |  |
| A8 | BiLSTM 256x2 + pointer | Sri capable not capable enough to play in IPL : Muralitharan |  |
| G0 | GRU 256 pointer x8.31 (as built) | Sri not are capable enough to play in IPL : Muralitharan |  |
| G1 | GRU 256 pointer x13 | Sri not are capable enough to play in IPL : <UNK> Muralitharan | Sri not are capable enough to play in IPL : Muttiah Muralitharan |
| G2 | GRU 256 no pointer x13 | Zimbabwe should have to play in IPL : Iyer 's Glenn Maxwell |  |
| G3 | GRU 512 pointer x13 | Sri Lankan cricketers not capable enough to play in IPL : <UNK> | Sri Lankan cricketers not capable enough to play in IPL : Muttiah |
| G4 | GRU 512 no pointer x13 | Zimbabwe has no longer to play in the tournament : Harbhajan |  |
| R0 | M4 scaled dot x1 (as built) | I don 't think driverless , not silly rubbishing : Union Minister |  |
| R1 | M4 scaled dot x13 | Video : Bengal captain to be a ball-boy : Reports |  |
| R2 | M4 Bahdanau x1 | Sachin Kohli to be renamed after Johan Cruyff |  |
| R3 | M4 Bahdanau x13 | Sri Lanka to be renamed Dharamsena to play in ourselves : Iyer |  |
| I1 | Ihina RNN 512 (her recipe) | Kumble has no reluctant to play in the IPL : Ashwin |  |
| I2 | Ihina RNN 512 + pointer (her recipe) | Sri Lankan cricketers are capable enough to play in IPL |  |

## id 9672

**Article:** The Indian e-commerce market could grow to almost $ 102 billion in 2020 from $ 16 billion in 2015 , according to a report by the Confederation of Indian Industry ( CII ) and consulting firm Deloitte . The rise of middle-class consumers aided by increased access to global products and delivery to remote locations would increase the number of online shoppers , it added .

**Reference:** E-comm market may grow to $ 102bn by 2020 : Report

| ID | Model | D2 | D2u |
|---|---|---|---|
| A1 | RNN 512 | India to spend $ 1 . 9 bn in November quarter |  |
| A2 | GRU 512 | India to spend $ 33 billion in 2016 |  |
| A3 | LSTM 512 | India to invest $ 725 million in 2016 : Report |  |
| A4 | BiLSTM 256x2 | Indian transactions could raise $ 85 billion in FY16 : Report |  |
| A5 | RNN 512 + pointer | Deloitte e-commerce to be $ 102 mn in 2020 |  |
| A6 | GRU 512 + pointer | India to grow $ 102 bn in 2020 |  |
| A7 | LSTM 512 + pointer | Indian market could grow $ 102 billion in 2015 |  |
| A8 | BiLSTM 256x2 + pointer | Startup to grow $ 102 billion in 2020 : Report |  |
| G0 | GRU 256 pointer x8.31 (as built) | Govt to grow $ 102 mn in 2020 : Report |  |
| G1 | GRU 256 pointer x13 | Indian market could grow $ 102 mn in 2020 : Report |  |
| G2 | GRU 256 no pointer x13 | India to spend $ 725 billion in 2016 : Report |  |
| G3 | GRU 512 pointer x13 | India to get $ 102 mn in 2020 : Report |  |
| G4 | GRU 512 no pointer x13 | Indian banks to raise $ 75 billion in 2016 : Report |  |
| R0 | M4 scaled dot x1 (as built) | India to spend ₹ 665cr crore in a day |  |
| R1 | M4 scaled dot x13 | India to spend $ 1 . 5 % in November quarter |  |
| R2 | M4 Bahdanau x1 | J & K belongs reversal on Twitter today |  |
| R3 | M4 Bahdanau x13 | Govt may invest $ 425 million in FY17 : Report |  |
| I1 | Ihina RNN 512 (her recipe) | India to spend $ 142 billion in 2016 |  |
| I2 | Ihina RNN 512 + pointer (her recipe) | CII to grow $ 102 mn in 2020 |  |

## id 9859

**Article:** Union Road Minister Nitin Gadkari reportedly ran into a man claiming to be his officer on special duty ( OSD ) at the Nagpur Airport . The man , who had demanded front-row seats and access to the VIP lounge at the airport , was exposed after Gadkari walked into the lounge and his assistant was informed about the ' officer ' .

**Reference:** Gadkari runs into man posing as his officer on special duty

| ID | Model | D2 | D2u |
|---|---|---|---|
| A1 | RNN 512 | ' Monkeygate ' burglar Vikas Kumar passes away at hospital |  |
| A2 | GRU 512 | Gadkari takes into man on his duty at Delhi Police |  |
| A3 | LSTM 512 | Gadkari turns into man to remove man 's body |  |
| A4 | BiLSTM 256x2 | Gadkari man tied into man 's duty on duty |  |
| A5 | RNN 512 + pointer | Nitin Gadkari to into man claiming to claiming officer |  |
| A6 | GRU 512 + pointer | Gadkari 's into man claiming to be officer on Nagpur Airport |  |
| A7 | LSTM 512 + pointer | Gadkari takes man claiming to OSD officer on Nagpur Airport |  |
| A8 | BiLSTM 256x2 + pointer | Gadkari gets man to be his officer on Nagpur Airport |  |
| G0 | GRU 256 pointer x8.31 (as built) | Gadkari meets into man claiming at Nagpur Airport |  |
| G1 | GRU 256 pointer x13 | Gadkari meets into man claiming to Nagpur duty |  |
| G2 | GRU 256 no pointer x13 | Gadkari meets man who tried on his body from Delhi |  |
| G3 | GRU 512 pointer x13 | Gadkari takes man into <UNK> duty on Nagpur | Gadkari takes man into OSD duty on Nagpur |
| G4 | GRU 512 no pointer x13 | Gadkari meets man who asked to leave on road |  |
| R0 | M4 scaled dot x1 (as built) | ' J & K facing huge losses in Maharashtra |  |
| R1 | M4 scaled dot x13 | Video : Understanding Nuclear Suppliers |  |
| R2 | M4 Bahdanau x1 | PM Modi 's BA degree authentic tax-free in J & K |  |
| R3 | M4 Bahdanau x13 | BJP corporator booked for forcing job aspirant in Delhi |  |
| I1 | Ihina RNN 512 (her recipe) | Gadkari gets into man accused to be his bank on train |  |
| I2 | Ihina RNN 512 + pointer (her recipe) | Nitin Gadkari meets man claiming to be his officer |  |

## id 9971

**Article:** The ' light pillar ' phenomenon , wherein multicoloured pillar-like patterns appear suspended in the sky , has been witnessed in numerous Russian cities . A Russian Academy of Sciences member explained the phenomenon , " The air was humid and then the water started to crystallise . Basically , pieces of ice or snowflakes started to form in the air . " The phenomenon occurs when ice crystals reflect light .

**Reference:** ' Light pillar ' phenomenon witnessed in Russia

| ID | Model | D2 | D2u |
|---|---|---|---|
| A1 | RNN 512 | Why is the significance of the Nirbhaya ? |  |
| A2 | GRU 512 | What is the significance of the strongest time in the ocean ? |  |
| A3 | LSTM 512 | ' J & K ' U ) has ' jungle leaf ' in response |  |
| A4 | BiLSTM 256x2 | What is the significance of ' extinction ' ? |  |
| A5 | RNN 512 + pointer | ' light pillar ' suspended in sky cities |  |
| A6 | GRU 512 + pointer | What is the ' light pillar ' ? |  |
| A7 | LSTM 512 + pointer | ' light pillar ' witnessed in Russian cities |  |
| A8 | BiLSTM 256x2 + pointer | Video explains ' light pillar ' witnessed in Russian cities |  |
| G0 | GRU 256 pointer x8.31 (as built) | ' light <UNK> ' to suspended in Russian cities | ' light pillar ' to suspended in Russian cities |
| G1 | GRU 256 pointer x13 | Why is the light <UNK> phenomenon ? | Why is the light pillar phenomenon ? |
| G2 | GRU 256 no pointer x13 | Why are the significance of mantras ? |  |
| G3 | GRU 512 pointer x13 | ' light <UNK> ' has witnessed in numerous cities | ' light pillar ' has witnessed in numerous cities |
| G4 | GRU 512 no pointer x13 | ' The Silence ' removed in Slovenian capital |  |
| R0 | M4 scaled dot x1 (as built) | New trailer of ' Popstar Daro ' released |  |
| R1 | M4 scaled dot x13 | India 's first tree dated in Namibia |  |
| R2 | M4 Bahdanau x1 | Video poster of Ajay Devgn 's ' Baadshaho ' released |  |
| R3 | M4 Bahdanau x13 | ' The Bachelor ' contestants discovered in Madagascar |  |
| I1 | Ihina RNN 512 (her recipe) | ' Second phase ' discovered in the air |  |
| I2 | Ihina RNN 512 + pointer (her recipe) | ' light pillar ' witnessed in Russian cities |  |

## id 9993

**Article:** US President Donald Trump posted on his social media platform Truth Social on Saturday that he 'll speak on telephone to Russian President Vladimir Putin and Ukrainian President Volodymyr Zelenskyy on May 19 . " Hopefully it will be a productive day , a ceasefire will take place and this very violent war , a war that should have never happened , will end , " Trump stated .

**Reference:** Will call Putin , Zelesnkyy on May 19 ; hopeful of ceasefire : Trump

| ID | Model | D2 | D2u |
|---|---|---|---|
| A1 | RNN 512 | Trump accuses Trump for ' irresponsible ' remarks |  |
| A2 | GRU 512 | Trump to bat on Russian President on Twitter |  |
| A3 | LSTM 512 | Donald Trump to appear on Russian envoy |  |
| A4 | BiLSTM 256x2 | Donald Trump calls on Ukraine 's social media |  |
| A5 | RNN 512 + pointer | US 'll be speak on telephone President : Trump |  |
| A6 | GRU 512 + pointer | Trump 's speak to Putin 's Truth Social platform |  |
| A7 | LSTM 512 + pointer | Trump mocks speak on Truth media on Putin |  |
| A8 | BiLSTM 256x2 + pointer | Trump , I 'm speak on telephone to Putin : Trump |  |
| G0 | GRU 256 pointer x8.31 (as built) | Trump to speak on telephone President Putin |  |
| G1 | GRU 256 pointer x13 | Trump asks Putin to speak Putin 's <UNK> on May 19 | Trump asks Putin to speak Putin 's Ukrainian on May 19 |
| G2 | GRU 256 no pointer x13 | Trump asks Trump to meet Trump visit |  |
| G3 | GRU 512 pointer x13 | Trump asks he to speak on Russian President |  |
| G4 | GRU 512 no pointer x13 | Don 't go on proposal to normalise Trump : Trump |  |
| R0 | M4 scaled dot x1 (as built) | ' J & K facing huge losses of India 's inauguration ' Cyber Pathshala ' |  |
| R1 | M4 scaled dot x13 | Video : Understanding Nuclear Suppliers to Donald Trump |  |
| R2 | M4 Bahdanau x1 | India 's largest marine reserve for $ 1 . 7 bn |  |
| R3 | M4 Bahdanau x13 | Trump 's spying on Tamilians TV channels : Trump |  |
| I1 | Ihina RNN 512 (her recipe) | Trump , Ivanka host meet to Italy : Trump |  |
| I2 | Ihina RNN 512 + pointer (her recipe) | Trump said to speak on telephone to Russian President Putin |  |
