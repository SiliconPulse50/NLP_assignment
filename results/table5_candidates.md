# 表5 候选误判样本（模型 ft_roberta_base_bal6r）

> 概率顺序：明确回答 Clear Reply / 含糊回避 Ambivalent / 拒绝回答 Clear Non-Reply

> 用法：读下面每一条，判断它为什么会判错，把原因填进表5 最后一列。

> **不要照抄这里的条数分配，也不要照抄我的措辞——原因必须你自己写。**


## 方向 CR→AMB（共 28 条，下列 3 条）

**#1　CR→AMB　回答 8 词　概率 0.096 / 0.892 / 0.012**

- 问题：Why shouldn't Americans see the U.S. policy regarding North Korea as a failed one?
- 回答：Because it takes time to get things done.
- 真实：Clear Reply　→　预测：Ambivalent

**#2　CR→AMB　回答 268 词　概率 0.354 / 0.636 / 0.009**

- 问题：Willingness to take action in order to prevent a similar outcome as in 1992.
- 回答：I'm concerned about the economy because I'm concerned about working Americans, concerned about people who want to put money on the table and save for their kids' education. That's why I'm concerned about the economy. I want Americans working.And there's no question, the economy has slowed down. You just cited another example of slowdown. I don't think we're headed to a recession, but no question, we're in a slowdown.……（全文 268 词）
- 真实：Clear Reply　→　预测：Ambivalent

**#3　CR→AMB　回答 725 词　概率 0.391 / 0.594 / 0.015**

- 问题：Do you trust or believe that the opposition will accept your invitation for a dialog?
- 回答：Well, to answer the first question, there's the financial problem, which is quite delicate in several markets. What I can tell you in relation to the case of Mexico, fortunately, our financial system has been solid enough to resist these critical times. I know that many central banks in several parts of the world, the European Union, the Federal Reserve in the U.S., and other central banks, have applied considerable ……（全文 725 词）
- 真实：Clear Reply　→　预测：Ambivalent


## 方向 AMB→CR（共 53 条，下列 3 条）

**#4　AMB→CR　回答 4 词　概率 0.953 / 0.043 / 0.004**

- 问题：Did she go already?
- 回答：Oh, she already has—[inaudible].
- 真实：Ambivalent　→　预测：Clear Reply

**#5　AMB→CR　回答 331 词　概率 0.638 / 0.356 / 0.006**

- 问题：Why does the asker request Israel to accept United Nations resolutions related to the Palestinian problem in order to facilitate a solution and end the occupation?
- 回答：Yes, actually, I'm asking Israel to negotiate in good faith with an elected leader of the Palestinian Territory to come up with a permanent solution that—look, the U.N. deal didn't work in the past. And so now we're going to have an opportunity to redefine the future by having a state negotiated between an elected leader of the Palestinian people as well as the Prime Minister of Israel. This is an opportunity to move……（全文 331 词）
- 真实：Ambivalent　→　预测：Clear Reply

**#6　AMB→CR　回答 814 词　概率 0.496 / 0.496 / 0.008**

- 问题：Do you want Israel to win the war on terror rather than stopping it?
- 回答：Look, we care deeply about the people whose lives have been affected in Lebanon, just like we care deeply about the people whose lives have been affected in Israel. There's over a million people in Israel that are threatened by this consistent rocket attack coming out of Lebanon. And, yes, we want to help people rebuild their lives, absolutely. But we also want to address the root causes of the problem, and the root ……（全文 814 词）
- 真实：Ambivalent　→　预测：Clear Reply


## 方向 CNR→AMB（共 5 条，下列 3 条）

**#7　CNR→AMB　回答 80 词　概率 0.169 / 0.787 / 0.044**

- 问题：Opinion on the potential duration of the diplomacy process
- 回答：You know, I don't know. I certainly want to solve this problem diplomatically, and I believe the best chance to do so is for there to be more than one voice speaking clearly to the Iranians. And I was pleased that we got a resolution, that there was a group of nations willing to come together to send a message to the Iranians—nations as diverse as China and Russia, plus the EU-3 and the United States.Kelly [Kelly O'D……（全文 80 词）
- 真实：Clear Non-Reply　→　预测：Ambivalent

**#8　CNR→AMB　回答 128 词　概率 0.119 / 0.839 / 0.042**

- 问题：Why would this be a good idea or not?
- 回答：No, I appreciate you trying to drag me in the '08 race. And this is the first attempt to do so, and I can understand why you would want to do that.I will tell you that, first of all, the American people have got to understand that here in the White House, we are concerned about high gasoline prices. We're concerned about high food prices. We're concerned about people staying in their homes. And we're concerned about ……（全文 128 词）
- 真实：Clear Non-Reply　→　预测：Ambivalent

**#9　CNR→AMB　回答 254 词　概率 0.115 / 0.823 / 0.062**

- 问题：What does President Kikwete think it says about America, that the country might elect a black President with African roots?
- 回答：It seemed like there was a lot of excitement for me—wait a minute. [] Maybe I—maybe you missed it.Anyway, look, my attitude toward Congress is, look, see what works. PEPFAR is working. It is a balanced program. It is an ABC program: abstinence, be faithful, and condoms. It's a program that's been proven effective. And I understand there's voices on both ends of the political spectrum trying to alter the program. I wo……（全文 254 词）
- 真实：Clear Non-Reply　→　预测：Ambivalent


## 方向 AMB→CNR（共 20 条，下列 3 条）

**#10　AMB→CNR　回答 9 词　概率 0.049 / 0.418 / 0.533**

- 问题：Do you like them?
- 回答：They may be a little too fancy for you.
- 真实：Ambivalent　→　预测：Clear Non-Reply

**#11　AMB→CNR　回答 323 词　概率 0.175 / 0.368 / 0.456**

- 问题：Why not talk to Syria and Iran directly about this crisis and have a back-and-forth conversation?
- 回答：Yes, that's an interesting question. I've been reading about that, that people have been posing that question. We have been in touch with Syria. Colin Powell sent a message to Syria in person. Dick Armitage traveled to Syria. Bill Burns traveled to Syria. We've got a consulate office in Syria. Syria knows what we think. The problem isn't us telling Syria what's on our mind, which is to stop harboring terror and to he……（全文 323 词）
- 真实：Ambivalent　→　预测：Clear Non-Reply

**#12　AMB→CNR　回答 988 词　概率 0.015 / 0.094 / 0.891**

- 问题：Does he pose any particular unique problems to deal with?
- 回答：It's hard for me to tell you what's on his mind. He lives in a very closed society. It's unlike our societies where we have press conferences and people are entitled to ask questions, and there's all kinds of discussions out of administrations and people saying this, saying that, and the other. This is a very closed society.We do know there's a lot of concentration camps. We do know that people are starving. As a mat……（全文 988 词）
- 真实：Ambivalent　→　预测：Clear Non-Reply


## 方向 CR→CNR（共 3 条，下列 3 条）

**#13　CR→CNR　回答 11 词　概率 0.080 / 0.089 / 0.831**

- 问题：The question Q is asking if the person being addressed voted in the Texas primary.
- 回答：I did, and I'm not telling you who. [] Thank you.
- 真实：Clear Reply　→　预测：Clear Non-Reply

**#14　CR→CNR　回答 117 词　概率 0.046 / 0.299 / 0.655**

- 问题：Communication with the Defense Secretary
- 回答：I think he made it pretty clear the removal of Saddam—I don't know about this column, but I know his previous statements, he said getting rid of Saddam Hussein was the right decision. But I haven't talked to him about the column. If I had to ask everybody in my Government to respond to columns and news stories, that's all I'd be doing, is talking to people in my Government.I am absolutely convinced Secretary Gates kn……（全文 117 词）
- 真实：Clear Reply　→　预测：Clear Non-Reply

**#15　CR→CNR　回答 143 词　概率 0.024 / 0.066 / 0.911**

- 问题：Assessment of the job performance
- 回答：I don't have any plans to reappoint him because I haven't thought about it. I will now think about it, now that you brought it up.The only—I can give you an assessment of how I thought he handled the case in Washington. I haven't been following the cases here. I thought in Washington, he handled the case with professionalism; he was very professional about it. You didn't see a lot of leaks; you didn't see a lot of sp……（全文 143 词）
- 真实：Clear Reply　→　预测：Clear Non-Reply
