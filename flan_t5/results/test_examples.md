# Six test examples

Drawn with `test.sample(6, random_state=42)`; each finalist decoded with beam 4, seed 42.

## 1. test id 9521

Arvind Panagariya, who resigned as Niti Aayog's Vice Chairman to return to academia, has said, "The kind of job I have in Columbia University would be almost impossible for me to get again." Panagariya further revealed he had talked about his resignation with PM Modi a couple of months ago. Notably, August 31 will be Panagariya's last day in office.

| | headline |
|---|---|
| **Reference** | Impossible to get my job in Columbia again: Panagariya |
| LoRA large r16 all | The kind of job I have in Columbia would be impossible to get again: Panagariya |
| Full FT base | Columbia job would be impossible for me to get again: Arvind Panagariya |
| LoRA base r16 all | Columbia job would be impossible for me to get again: Arvind Panagariya |
| Head-only L1 w256 ReLU | Arvind Panagariya resigns as Niti Aayog's Vice Chairman |

## 2. test id 9737

Kings XI Punjab pacer Sandeep Sharma promised team owner Preity Zinta that he would take four wickets against Royal Challengers Bangalore on Friday if she gave him match tickets for his family. Sandeep took three wickets, becoming the first to dismiss Chris Gayle, Virat Kohli and AB de Villiers in the same match, and was named Man of the Match.

| | headline |
|---|---|
| **Reference** | Sandeep promised 4 wickets to Preity in exchange for tickets |
| LoRA large r16 all | Sandeep Sharma promises to take 4 wickets for Preity Zinta |
| Full FT base | Sandeep promises to take 4 wickets if Zinta gives him tickets |
| LoRA base r16 all | Sandeep to take 4 wickets if Zinta gives him tickets |
| Head-only L1 w256 ReLU | Kings XI pacer Sandeep Sharma promises to take 4 wickets against Royal Challengers Bangalore |

## 3. test id 9740

The government is planning to manufacture a "second line" of fighter planes for the Indian Air Force under the Make in India project, said Air Chief Marshal Arup Raha on Friday. The move is aimed at refurbishing the falling number of fighter aircraft, he added. Aircraft like the MiG-29, Jaguar and Mirage are being upgraded, Raha further said.

| | headline |
|---|---|
| **Reference** | IAF to get fighter planes under Make in India |
| LoRA large r16 all | Govt to manufacture 'second line' fighter planes for IAF |
| Full FT base | Govt to manufacture second line of fighter planes for IAF: Air Chief |
| LoRA base r16 all | Govt to make 'second line' fighter planes for Air Force |
| Head-only L1 w256 ReLU | Air Force to build 2nd line of fighter planes under Make in India project |

## 4. test id 9660

Speaking at the inauguration of the Vibrant Gujarat Summit, PM Narendra Modi on Tuesday said, "We have become 6th largest manufacturing country in the world." Modi further said, "Over last two and a half years, we have also evolved a culture of healthy competitions among states, being rated on parameters on good governance and have delivered quick results."

| | headline |
|---|---|
| **Reference** | India now world's 6th largest manufacturing nation: Modi |
| LoRA large r16 all | We have become 6th largest manufacturing country in world: PM Modi |
| Full FT base | We have become 6th largest manufacturing country in the world: PM Modi |
| LoRA base r16 all | We have become 6th largest manufacturing country in the world: PM Modi |
| Head-only L1 w256 ReLU | India becomes 6th largest manufacturing country in world: PM Modi |

## 5. test id 9411

September 14 is celebrated as 'Hindi Diwas' every year across the country as the language was adopted as an official language of the Indian union by the Constituent Assembly on this day in 1949. While there are 22 scheduled languages in India, only Hindi and English are official languages. Notably, there is no national language of India.

| | headline |
|---|---|
| **Reference** | Why was September 14 chosen to celebrate Hindi Diwas? |
| LoRA large r16 all | September 14 is celebrated as 'Hindi Diwas' in India |
| Full FT base | Hindi Diwas celebrated on September 14 |
| LoRA base r16 all | Hindi Diwas celebrated on September 14 |
| Head-only L1 w256 ReLU | Hindi is celebrated as 'Hindi Diwas' every year across India |

## 6. test id 9678

A theatre in Bengaluru on Friday played the second half of 'Baahubali: The Conclusion' first. Viewers reportedly realised this after the climax scene and asked the theatre to play the movie again from the beginning. A user tweeted, "I was there...Thought if u have this much great war sequence in First half how it is going to be in second."

| | headline |
|---|---|
| **Reference** | Bengaluru theatre plays second half of Baahubali 2 first |
| LoRA large r16 all | 'Baahubali: The Conclusion' played first in Bengaluru |
| Full FT base | Bengaluru theatre plays 'Baahubali: The Conclusion' 2nd time |
| LoRA base r16 all | Bengaluru theatre plays 'Baahubali: The Conclusion' 2nd time |
| Head-only L1 w256 ReLU | 'Baahubali: The Conclusion' was first played at a theatre in Bengaluru |
