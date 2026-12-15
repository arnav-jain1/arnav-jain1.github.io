# LLM Pilot benchmark and training
I used X-Plane as a benchmark for OpenAI models and then trained my own LLM to land a plane on X-plane. Here's a video of my model landing a plane and an explanation on how I got it to work.

<video controls playsinline preload="none" width="100%" poster="attachments/model13-kmci.jpg" aria-label="Model 13 at Kansas City">
  <source src="attachments/model13-kmci.mp4" type="video/mp4">
  <a href="attachments/model13-kmci.mp4">A video of the local model landing at MCI</a>
</video>

[Local model at Kansas City](attachments/model13-kmci.mp4) A video of the local model landing at MCI

## Benchmark

This initially started as a benchmark to see if new OpenAI models could fly a plane on X-plane if they were given telemetry data (that a human would have access to, like airspeed, heading, pitch, roll, etc) and pictures from the cockpit. I created a small MCP and told the model to use it to land a Cessna 172 at MCI from a 2nm approach. I started this benchmark upon the release of 6.2 Astra, and the model did not do well. For 6.2 Astra, there were two crashes in and 3 landings not on the runway. The other models (6.2 Sol, 6.1 Terra) all crashed or flew off too far to find the runway. Since then, Astra 6.3 has released and it's MUCH better. It landed on the runway 4/7 times, but often had hard langings of 3-5Gs.

<video controls playsinline preload="none" width="100%" poster="attachments/astra-5g.jpg" aria-label="Astra 6.3 Low at Kansas City">
  <source src="attachments/astra-5g.mp4" type="video/mp4">
  <a href="attachments/astra-5g.mp4">Astra 6.3 Low at Kansas City</a>
</video>

[Astra 6.3 Low at Kansas City](attachments/astra-5g.mp4)

I think this shows that the models are learning the world better, but 1 big issue still remains before they can perform real-world tasks: time. The models, on average, took about 4 seconds to respond. This is FAR too long for flying a plane. Just to double check, I measured the latency between getting the picture in the cockpit and the info to OpenAI servers to be about 250ms, plus under 50ms to get the output from the servers and apply the decision, far lower than the total time between the decisions. Additionally, when I made the model aware of the delay, it seemed to overcompensate and make drastic turns leading to a crash.

![The cockpit view at impact, banked over the grass left of runway 01L](attachments/astra-crash.jpg)

Another area they were poorer at was understanding acceptable flying. There landings were extremely hard with sharp turns, steep descents, and an overall extremely uncomfortable ride. They were totally okay with landing on taxiways even when they were told to simulate landing at a real airport with passenger on board.

Finally, I also tried to test their spacial awareness. I recorded a flight that flew over 3 different cities using an odd route. I sent the video to the model to look at once and then asked it how to get to each of the 3 cities from where the video ended. The directions the model gave were completely incorrect. It felt like the model was completely lost but would still affirm that it knew where it was. Note that this test was more informal and tried with 6.1 Terra. It's a test I am working on formalizing more right now.

## Training my own model

Seeing the poor results from the 6.2 models, I decided to train my own LLM instead but this was much harder than I anticipated. For the model, I used SmolVLM-256M-Instruct because I found it to be the fastest on my PC. The first attempt I had, I essentially tried using self learning. I would have the model fly and collect its data. I would then go back and try to find where it diverted from the glide slope and apply changes to 5 different models and then pick the best one. This sort of worked. It took about 30 iterations to get to the point of landing on the runway, but doing so in a way that would have most definitely destroyed the plane in real life (~9G landing). 

From here, I made a script that would take in telemetry data that a human wouldn't have access to (like roll rate, distance from center line, etc) and land the plane perfectly. It would control the plane using the same MCP that the model used and I would use those decisions to train the model. I can save the decisions along with a video of the flight to get the data to train the model. The idea here was that the model would be able to understand what to do from the images rather than simulator specifc data. Initially this also had quite a few issues. The first one was timing related. I was able to get the model down to about 5 decisions a second while the script I had could do 24. This caused the model to stick with drifts to the left or the right a bit longer which wasn't ideal. To fix this, I optimized the model and MCP even further to get about 6.4 controls a second and lowered the script to the same amount as well. 

After that the main issue was the model drifting away from where the script was. It would be slightly further from the glide slope than it should be, and would freak out. To fix this, I let the the model fly for a bit, then have the script take over. This would generate the data needed for the model to be able to land properly. This is a technique called DAgger and this worked remarkably well. I was able to get the model to land consistently at airports within the dataset, and it was able to sometimes land at airports outside of the dataset as well.

<video controls playsinline preload="none" width="100%" poster="attachments/dagger-takeover.jpg" aria-label="A teacher takeover at Omaha">
  <source src="attachments/dagger-takeover.mp4" type="video/mp4">
  <a href="attachments/dagger-takeover.mp4">Script takes control</a>
</video>

[Script takes control](attachments/dagger-takeover.mp4) The Model flies for 4 seconds, it then deviates from the expected height so the script takes over. 

Overall, my training approach was as follows: initially train the model with a bunch of landings in calm and turbulent weather with the data generated from the script, then train it further using DAgger. From here, I am trying to get the model to generalize the landing a bit more. My first model was able to land at new airports 20-30% of the time, and I now have the number up to about 50%, but it still isn't ideal. The main issue I am facing is just data. Getting one flight takes about 3-5 minutes and then testing it once is about the same amount of time. Generally, RL frameworks have many instances running at once which my computer simply cannot handle. Additionally, I think creating a neural network from scratch would be better than using a pretrained LLM, but LLMs are cooler and I think with enough compute, I can make an LLM fly just as well as a human on X-plane.

## Model, MCP and Flight Recordings

- [Download my trained model on Hugging Face](https://huggingface.co/Arnavldk/SmolVLM-256M-Instruct_Pilot_1)
- [Access the X-Plane Pilot MCP on GitHub](https://github.com/arnav-jain1/xplane-pilot-mcp)
- [Watch all OpenAI model landing attempts](https://youtu.be/AahhuH5slAk)
- [Watch my local model land at three different airports](https://youtu.be/qbabuZ1srwU)