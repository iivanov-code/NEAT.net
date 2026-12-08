using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using NEAT.Net.Abstrations;
using NEAT.Net.Abstrations.Interfaces;
using NEAT.Net.Networks;
using Xunit;
using ActivationTypes = ANN.Net.Abstractions.Enums.ActivationTypes;

namespace NEAT.Net.Tests
{
    [Collection(RandomCollection.Name)]
    public class LearningEvaluatorTests
    {
        private static readonly PhenotypeSettings Linear = new PhenotypeSettings
        {
            HiddenActivationType = ActivationTypes.Identity,
            OutputActivationType = ActivationTypes.Identity
        };

        private static readonly NeatSettings LinearGenes = new NeatSettings
        {
            HiddenActivations = new[] { ActivationTypes.Identity },
            OutputActivations = new[] { ActivationTypes.Identity }
        };

        private static readonly float[][] XorInputs = { new[] { 0f, 0f }, new[] { 0f, 1f }, new[] { 1f, 0f }, new[] { 1f, 1f } };
        private static readonly float[] XorTargets = { 0f, 1f, 1f, 0f };

        private static readonly LearningSample[] Xor =
            Enumerable.Range(0, 4).Select(i => new LearningSample(new Quad[] { XorInputs[i][0], XorInputs[i][1] }, new Quad[] { XorTargets[i] })).ToArray();

        /// <summary>
        /// Fitness 1 / (1 + mean squared error) on its training samples
        /// </summary>
        private sealed class SampleEvaluator : LearningNetworkEvaluator
        {
            private readonly LearningSample[] samples;

            public SampleEvaluator(IGenome genome, IInnovationGenerator generator, LearningSample[] samples, NeatSettings settings,
                                   LifetimeLearningSettings learning, PhenotypeSettings phenotype = null)
                : base(genome, generator, settings, learning, phenotype)
            {
                this.samples = samples;
            }

            public LearningResult LastResult { get; private set; }

            protected override IReadOnlyList<LearningSample> TrainingSamples => samples;

            public float Error(IGraphNetwork network)
            {
                return samples.Average(x =>
                {
                    float difference = network.Propagate(x.Inputs)[0] - x.Targets[0];
                    return difference * difference;
                });
            }

            protected override float EvaluateNetwork(IGraphNetwork network, IGenome genome, LearningResult learning)
            {
                LastResult = learning;
                float error = Error(network);
                return float.IsNaN(error) ? 0 : 1 / (1 + error);
            }
        }

        private sealed class PlainXorEvaluator : NetworkEvaluator
        {
            public PlainXorEvaluator(IGenome genome, IInnovationGenerator generator) : base(genome, generator, 150) { }

            protected override float EvaluateNetwork(IGraphNetwork network, IGenome genome) => XorScore(network);
        }

        private sealed class LearningXorEvaluator : LearningNetworkEvaluator
        {
            public LearningXorEvaluator(IGenome genome, IInnovationGenerator generator, LifetimeLearningSettings learning)
                : base(genome, generator, 150, learning)
            { }

            protected override IReadOnlyList<LearningSample> TrainingSamples => Xor;

            protected override float EvaluateNetwork(IGraphNetwork network, IGenome genome, LearningResult learning) => XorScore(network);
        }

        private static float XorScore(IGraphNetwork network)
        {
            float error = 0;
            for (int i = 0; i < 4; i++) error += Math.Abs(network.Propagate(XorInputs[i][0], XorInputs[i][1])[0] - XorTargets[i]);
            return float.IsNaN(error) ? 0 : (4 - error) * (4 - error);
        }

        private static int XorCorrect(IGraphNetwork network)
        {
            return Enumerable.Range(0, 4).Count(i => Math.Abs(network.Propagate(XorInputs[i][0], XorInputs[i][1])[0] - XorTargets[i]) < 0.5f);
        }

        /// <summary>
        /// Samples of y = a*x0 + b*x1 + c on a grid
        /// </summary>
        private static LearningSample[] LinearSamples(float a, float b, float c)
        {
            return (from i in Enumerable.Range(0, 5)
                    from j in Enumerable.Range(0, 5)
                    let x0 = (i / 2f) - 1
                    let x1 = (j / 2f) - 1
                    select new LearningSample(new Quad[] { x0, x1 }, new Quad[] { (a * x0) + (b * x1) + c })).ToArray();
        }

        private static (Genome Genome, InnovationGenerator Generator) LinearGenome(float weight)
        {
            var generator = new InnovationGenerator();
            Genome genome = Genome.CreateMinimal(2, 1, generator, settings: LinearGenes);
            foreach (IConnectionGene connection in genome.Connections.Values) connection.Weight = weight;
            return (genome, generator);
        }

        private static float[] Weights(IGenome genome) => genome.Connections.Values.OrderBy(x => x.Innovation).Select(x => x.Weight).ToArray();

        private static SampleEvaluator Evaluator(Genome genome, InnovationGenerator generator, LearningSample[] samples,
                                                 LifetimeLearningSettings learning, NeatSettings settings = null)
        {
            settings ??= new NeatSettings { PopulationSize = 10 };
            return new SampleEvaluator(genome, generator, samples, settings, learning, Linear);
        }

        [Fact]
        public void Lamarckian_WritesTheTrainedWeightsIntoTheGenome()
        {
            var (genome, generator) = LinearGenome(0.1f);
            var evaluator = Evaluator(genome, generator, LinearSamples(1, -1, 0.5f), new LifetimeLearningSettings { Epochs = 100, LearningRate = 0.05f });

            float fitness = evaluator.EvaluateGenome(genome);

            float[] weights = Weights(genome);
            Assert.Equal(1f, weights[0], 2);
            Assert.Equal(-1f, weights[1], 2);
            Assert.Equal(0.5f, weights[2], 2);
            Assert.True(fitness > 0.999f, $"fitness {fitness}");

            // the genome now computes what its trained network computed
            Assert.True(evaluator.Error(genome.ToNetwork(Linear)) < 1e-4f);
        }

        [Fact]
        public void Lamarckian_OffspringContinueFromWhatTheirParentsLearned()
        {
            var (genome, generator) = LinearGenome(0.1f);
            var evaluator = Evaluator(genome, generator, LinearSamples(1, -1, 0.5f), new LifetimeLearningSettings { Epochs = 2, LearningRate = 0.05f });

            float[] errors = new float[6];
            for (int i = 0; i < errors.Length; i++)
            {
                evaluator.EvaluateGenome(genome);
                errors[i] = evaluator.Error(genome.ToNetwork(Linear));
            }

            for (int i = 1; i < errors.Length; i++)
            {
                Assert.True(errors[i] < errors[i - 1], $"error {errors[i]} after {errors[i - 1]}");
            }
        }

        [Fact]
        public void Baldwinian_KeepsTheBornWeightsButScoresTheTrainedNetwork()
        {
            var (genome, generator) = LinearGenome(0.1f);
            var evaluator = Evaluator(genome, generator, LinearSamples(1, -1, 0.5f),
                                      new LifetimeLearningSettings { Inheritance = LearningInheritance.Baldwinian, Epochs = 100, LearningRate = 0.05f });
            float untrained = 1 / (1 + evaluator.Error(genome.ToNetwork(Linear)));

            float fitness = evaluator.EvaluateGenome(genome);

            Assert.All(Weights(genome), x => Assert.Equal(0.1f, x));
            Assert.True(untrained < 0.7f, $"untrained {untrained}");
            Assert.True(fitness > 0.999f, $"fitness {fitness}");

            // the trained network of the genome is the one that was scored
            IGraphNetwork trained = evaluator.ToTrainedNetwork(genome, out LearningResult result);
            Assert.Equal(fitness, 1 / (1 + evaluator.Error(trained)), 6);
            Assert.Equal(100, result.Epochs);
        }

        [Fact]
        public void Lamarckian_KeepsTheWeightsWithinMaxWeight()
        {
            var (genome, generator) = LinearGenome(0.1f);
            var evaluator = Evaluator(genome, generator, LinearSamples(20, 0, 0), new LifetimeLearningSettings { Epochs = 200, LearningRate = 0.05f },
                                      new NeatSettings { PopulationSize = 10, MaxWeight = 5 });

            evaluator.EvaluateGenome(genome);

            float[] weights = Weights(genome);
            Assert.Equal(5f, weights[0]);
            Assert.All(weights, x => Assert.InRange(x, -5f, 5f));
        }

        [Fact]
        public void Lamarckian_KeepsTheBornWeightsWhenTrainingDiverges()
        {
            var (genome, generator) = LinearGenome(0.1f);
            var samples = new[] { new LearningSample(new Quad[] { 1000, -1000 }, new Quad[] { 1000 }) };
            var evaluator = Evaluator(genome, generator, samples, new LifetimeLearningSettings { Epochs = 50, LearningRate = 1 });

            evaluator.EvaluateGenome(genome);

            Assert.True(float.IsNaN(evaluator.LastResult.Loss) || float.IsInfinity(evaluator.LastResult.Loss));
            Assert.All(Weights(genome), x => Assert.Equal(0.1f, x));
        }

        [Fact]
        public void TargetLoss_StopsTrainingEarly()
        {
            var (genome, generator) = LinearGenome(0.1f);
            var learning = new LifetimeLearningSettings { Epochs = 500, LearningRate = 0.05f, TargetLoss = 0.001f };
            var evaluator = Evaluator(genome, generator, LinearSamples(1, -1, 0.5f), learning);

            evaluator.ToTrainedNetwork(genome, out LearningResult result);

            Assert.InRange(result.Epochs, 2, 499);
            Assert.True(result.Loss <= 0.001f, $"loss {result.Loss}");

            // the epoch before did not reach the target
            learning.Epochs = result.Epochs - 1;
            evaluator.ToTrainedNetwork(genome, out LearningResult before);
            Assert.True(before.Loss > 0.001f, $"loss {before.Loss}");
        }

        [Fact]
        public void Loss_IsTheMeanLossOfTheEpoch()
        {
            var (genome, generator) = LinearGenome(0.3f);
            LearningSample[] samples = LinearSamples(1, -1, 0.5f);
            var evaluator = Evaluator(genome, generator, samples, new LifetimeLearningSettings { Epochs = 1, LearningRate = 1e-6f, Shuffle = false });

            evaluator.ToTrainedNetwork(genome, out LearningResult result);

            // a learning rate this small leaves the weights as they were, so every sample has its untrained loss
            IGraphNetwork network = genome.ToNetwork(Linear);
            foreach (var optimizer in network.Optimizers) optimizer.LearningRate = 1e-6f;
            float expected = samples.Average(x =>
            {
                network.Propagate(x.Inputs);
                return (float)network.Backpropagate(x.Targets);
            });

            Assert.Equal(1, result.Epochs);
            Assert.True(expected > 0.01f);
            Assert.Equal(expected, result.Loss, 4);
        }

        [Fact]
        public void ZeroEpochs_ScoresTheUntrainedNetwork()
        {
            var (genome, generator) = LinearGenome(0.3f);
            var evaluator = Evaluator(genome, generator, LinearSamples(1, -1, 0.5f), new LifetimeLearningSettings { Epochs = 0 });

            float fitness = evaluator.EvaluateGenome(genome);

            Assert.Equal(1 / (1 + evaluator.Error(genome.ToNetwork(Linear))), fitness);
            Assert.All(Weights(genome), x => Assert.Equal(0.3f, x));
            Assert.Equal(0, evaluator.LastResult.Epochs);
            Assert.True(float.IsNaN(evaluator.LastResult.Loss));
        }

        [Fact]
        public void Shuffle_ChangesTheOrderOnlyWithTheSeed()
        {
            static float[] Train(bool shuffle, int seed)
            {
                var (genome, generator) = LinearGenome(0.1f);
                var evaluator = Evaluator(genome, generator, LinearSamples(1, -1, 0.5f),
                                          new LifetimeLearningSettings { Epochs = 3, LearningRate = 0.1f, Shuffle = shuffle, Seed = seed });
                evaluator.EvaluateGenome(genome);
                return Weights(genome);
            }

            Assert.Equal(Train(true, 1), Train(true, 1));
            Assert.NotEqual(Train(true, 1), Train(true, 2));
            Assert.NotEqual(Train(true, 1), Train(false, 1));
            Assert.Equal(Train(false, 1), Train(false, 2));
        }

        [Fact]
        public void Evolution_GoesTheSameOnAnyNumberOfThreads()
        {
            static (float[] Fitness, float[] Weights) Run(int threads)
            {
                using var seed = new SeededRandom(5);
                var generator = new InnovationGenerator();
                var evaluator = new LearningXorEvaluator(Genome.CreateMinimal(2, 1, generator), generator,
                                                         new LifetimeLearningSettings { Epochs = 5, LearningRate = 1 })
                {
                    MaxDegreeOfParallelism = threads
                };

                for (int i = 0; i < 8; i++) evaluator.Evaluate();
                evaluator.EvaluateGenomes();

                return (evaluator.Genomes.Select(x => x.Fitness).ToArray(), evaluator.Genomes.SelectMany(Weights).ToArray());
            }

            var single = Run(1);
            var parallel = Run(-1);

            Assert.Equal(single.Fitness, parallel.Fitness);
            Assert.Equal(single.Weights, parallel.Weights);
        }

        /// <summary>
        /// On five seeds plain NEAT needed 83, 25, 92, 45 and 111 generations, Lamarckian NEAT 22, 25, 16, 36 and 33
        /// </summary>
        [Fact]
        public void Lamarckian_SolvesXorInFewerGenerationsThanPlainNeat()
        {
            static int Generations(Func<IGenome, IInnovationGenerator, Evaluator> create, int seed)
            {
                using var random = new SeededRandom(seed);
                var generator = new InnovationGenerator();
                Evaluator evaluator = create(Genome.CreateMinimal(2, 1, generator), generator);
                for (int i = 1; i <= 300; i++)
                {
                    evaluator.Evaluate();
                    if (XorCorrect(evaluator.FittestGenome.ToNetwork()) == 4) return i;
                }

                return 300;
            }

            var learning = new LifetimeLearningSettings { Epochs = 10, LearningRate = 1 };
            int[] plain = Enumerable.Range(0, 5).Select(seed => Generations((g, x) => new PlainXorEvaluator(g, x), seed)).ToArray();
            int[] lamarckian = Enumerable.Range(0, 5).Select(seed => Generations((g, x) => new LearningXorEvaluator(g, x, learning), seed)).ToArray();

            Assert.All(lamarckian, x => Assert.True(x < 300, "Lamarckian NEAT did not solve XOR"));
            Assert.True(lamarckian.Sum() * 2 < plain.Sum(), $"Lamarckian {string.Join(", ", lamarckian)}, plain {string.Join(", ", plain)}");
        }

        [Fact]
        public void Settings_RejectInvalidValues()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new LifetimeLearningSettings { Epochs = -1 }.Validate());
            Assert.Throws<ArgumentOutOfRangeException>(() => new LifetimeLearningSettings { LearningRate = 0 }.Validate());
            Assert.Throws<ArgumentOutOfRangeException>(() => new LifetimeLearningSettings { LearningRate = 1.5f }.Validate());
            Assert.Throws<ArgumentOutOfRangeException>(() => new LifetimeLearningSettings { LearningRate = float.NaN }.Validate());
            Assert.Throws<ArgumentOutOfRangeException>(() => new LifetimeLearningSettings { TargetLoss = -1 }.Validate());
            Assert.Throws<ArgumentOutOfRangeException>(() => new LifetimeLearningSettings { TargetLoss = float.PositiveInfinity }.Validate());
            Assert.Throws<ArgumentOutOfRangeException>(() => new LifetimeLearningSettings { Inheritance = (LearningInheritance)7 }.Validate());
            new LifetimeLearningSettings { LearningRate = 1, Epochs = 0 }.Validate();

            var (genome, generator) = LinearGenome(0.1f);
            Assert.Throws<ArgumentOutOfRangeException>(() => Evaluator(genome, generator, Xor, new LifetimeLearningSettings { Epochs = -1 }));
            Assert.Throws<ArgumentNullException>(() => new LearningSample(null, new Quad[1]));
            Assert.Throws<ArgumentNullException>(() => new LearningSample(new Quad[1], null));

            // changed settings are checked before the next generation
            var evaluator = Evaluator(genome, generator, Xor, new LifetimeLearningSettings());
            evaluator.Learning.LearningRate = 2;
            Assert.Throws<ArgumentOutOfRangeException>(evaluator.Evaluate);
            Assert.Throws<ArgumentOutOfRangeException>(() => genome.ApplyWeights(genome.ToNetwork(), 0));
        }
    }
}
